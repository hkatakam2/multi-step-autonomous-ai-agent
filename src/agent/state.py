"""Typed LangGraph state definition for the guarded ReAct + HITL loop."""

from typing import Annotated, Any, NotRequired, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Shared state passed across the `agent`, `tool_gate`, and `tools` nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int
    completed_tools: NotRequired[list[str]]
    call_signatures: NotRequired[list[str]]
    approved_tool_calls: NotRequired[list[dict[str, Any]]]
    guardrail_events: NotRequired[list[dict[str, Any]]]
