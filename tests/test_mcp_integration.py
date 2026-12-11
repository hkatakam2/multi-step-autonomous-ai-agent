"""Deterministic integration tests for Slice 2 (LangGraph <-> MCP stdio server)."""

import ast
import asyncio
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agent.graph import build_agent_graph
from agent.mcp_client import open_mcp_tool_session

_SRC_AGENT_DIR = Path(__file__).resolve().parents[1] / "src" / "agent"


class FakeToolCallingLLM:
    """Minimal fake LLM supporting bind_tools() and scripted AIMessage responses."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "FakeToolCallingLLM":
        self.bound_tools = tools
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        if self._index < len(self._responses):
            reply = self._responses[self._index]
            self._index += 1
        else:
            reply = self._responses[-1]
        return reply.model_copy(update={"id": None})


def test_mcp_server_discovers_all_retail_tools_and_policy() -> None:
    async def _run() -> None:
        async with open_mcp_tool_session() as bundle:
            tool_names = {tool.name for tool in bundle.tools}
            assert len(bundle.tools) == 16
            assert {
                "find_user_id_by_name_zip",
                "get_order_details",
                "cancel_pending_order",
                "list_all_product_types",
            }.issubset(tool_names)
            for tool in bundle.tools:
                assert isinstance(tool.args_schema, dict)
                assert tool.args_schema.get("type") == "object"
            assert "Retail agent policy" in bundle.policy

    asyncio.run(_run())


def test_langgraph_agent_executes_multi_step_tools_over_mcp() -> None:
    async def _run() -> None:
        fake_llm = FakeToolCallingLLM(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "name": "find_user_id_by_name_zip",
                            "args": {
                                "first_name": "Sofia",
                                "last_name": "Rossi",
                                "zip": "78784",
                            },
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_2",
                            "name": "get_user_details",
                            "args": {"user_id": "sofia_rossi_8776"},
                        }
                    ],
                ),
                AIMessage(content="Sofia Rossi's email is sofia.rossi2645@example.com."),
            ]
        )

        async with open_mcp_tool_session() as bundle:
            graph = build_agent_graph(
                llm=fake_llm,
                tools=bundle.tools,
                policy=bundle.policy,
                max_steps=6,
            )
            result = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="Look up Sofia Rossi in 78784")],
                    "step_count": 0,
                }
            )

        assert result["step_count"] == 3
        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 2
        assert "sofia_rossi_8776" in tool_messages[0].content
        assert "sofia.rossi2645@example.com" in tool_messages[1].content
        assert result["messages"][-1].content == (
            "Sofia Rossi's email is sofia.rossi2645@example.com."
        )

    asyncio.run(_run())


def test_mcp_tool_error_returns_structured_message() -> None:
    async def _run() -> None:
        fake_llm = FakeToolCallingLLM(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_err",
                            "name": "get_order_details",
                            "args": {"order_id": "#W_NONEXISTENT"},
                        }
                    ],
                ),
                AIMessage(content="I could not find that order ID."),
            ]
        )

        async with open_mcp_tool_session() as bundle:
            graph = build_agent_graph(
                llm=fake_llm,
                tools=bundle.tools,
                policy=bundle.policy,
                max_steps=5,
            )
            result = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="Check order #W_NONEXISTENT")],
                    "step_count": 0,
                }
            )

        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 1
        assert "Tool error (get_order_details):" in tool_messages[0].content
        assert result["messages"][-1].content == "I could not find that order ID."

    asyncio.run(_run())


def test_agent_runtime_is_decoupled_from_tau2() -> None:
    for filename in ("graph.py", "mcp_client.py"):
        source = (_SRC_AGENT_DIR / filename).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.append(node.module)

        for mod in imported_modules:
            assert not mod.startswith("tau2"), f"{filename} must not import {mod}"
            assert not mod.startswith("agent.tools"), f"{filename} must not import {mod}"
