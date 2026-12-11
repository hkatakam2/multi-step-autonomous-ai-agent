"""Deterministic smoke tests for Slice 1 (no live LLM API key required)."""

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agent.graph import build_retail_agent_graph
from agent.tools import load_retail_environment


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


def test_retail_environment_loads_tools_and_policy() -> None:
    bundle = load_retail_environment()
    tool_names = {tool.name for tool in bundle.tools}

    assert "Retail agent policy" in bundle.policy
    assert {
        "find_user_id_by_name_zip",
        "find_user_id_by_email",
        "get_user_details",
        "get_order_details",
        "cancel_pending_order",
    }.issubset(tool_names)


def test_react_loop_executes_tool_and_finishes() -> None:
    bundle = load_retail_environment()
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
            AIMessage(content="Found your user ID: sofia_rossi_8776."),
        ]
    )

    graph = build_retail_agent_graph(
        llm=fake_llm,
        tools=bundle.tools,
        policy=bundle.policy,
        max_steps=5,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="Look me up: Sofia Rossi, 78784")], "step_count": 0}
    )

    assert result["step_count"] == 2
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "sofia_rossi_8776" in tool_messages[0].content
    assert result["messages"][-1].content == "Found your user ID: sofia_rossi_8776."


def test_max_steps_stops_infinite_loop() -> None:
    bundle = load_retail_environment()
    looping_llm = FakeToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_loop",
                        "name": "list_all_product_types",
                        "args": {},
                    }
                ],
            )
        ]
    )

    graph = build_retail_agent_graph(
        llm=looping_llm,
        tools=bundle.tools,
        policy=bundle.policy,
        max_steps=3,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="List product types")], "step_count": 0}
    )

    assert result["step_count"] == 3
