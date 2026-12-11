"""Domain-agnostic MCP client adapter converting MCP tools & resources for LangGraph."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import mcp.types as mcp_types
from langchain_core.tools import StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.observability import get_tracer

DEFAULT_SERVER_ARGS: tuple[str, ...] = ("-m", "mcp_servers.retail_server")
DEFAULT_POLICY_URI = "tau2://retail/policy"


@dataclass
class MCPToolBundle:
    """Discovered LangChain tools, policy text, and live MCP client session."""

    tools: list[StructuredTool]
    policy: str
    session: ClientSession


def _extract_text_content(result: mcp_types.CallToolResult) -> str:
    """Join text blocks returned by an MCP call_tool invocation."""
    parts: list[str] = []
    for item in result.content:
        if isinstance(item, mcp_types.TextContent):
            parts.append(item.text)
        else:
            parts.append(str(item))
    return "\n".join(parts)


def _derive_tool_metadata(mcp_tool: mcp_types.Tool) -> dict[str, Any]:
    """Extract risk tier and preconditions from MCP tool metadata/annotations."""
    meta = mcp_tool.meta or {}
    risk_tier = meta.get("risk_tier")
    if risk_tier not in ("read", "irreversible"):
        annotations = mcp_tool.annotations
        if annotations is not None and (
            annotations.destructive_hint is True or annotations.read_only_hint is False
        ):
            risk_tier = "irreversible"
        else:
            risk_tier = "read"

    required_preconditions = meta.get("required_preconditions", [])
    return {
        "risk_tier": risk_tier,
        "required_preconditions": required_preconditions,
    }


def _mcp_tool_to_langchain(
    session: ClientSession,
    mcp_tool: mcp_types.Tool,
) -> StructuredTool:
    """Wrap one MCP Tool definition as an async LangChain StructuredTool."""
    tool_name = mcp_tool.name
    description = mcp_tool.description or tool_name
    input_schema = mcp_tool.input_schema
    metadata = _derive_tool_metadata(mcp_tool)

    async def _call(**kwargs: Any) -> str:
        tracer = get_tracer("tau2.mcp")
        with tracer.start_as_current_span(f"mcp.call_tool.{tool_name}") as span:
            span.set_attribute("openinference.span.kind", "TOOL")
            span.set_attribute("tool.name", tool_name)
            span.set_attribute("mcp.tool.risk_tier", metadata["risk_tier"])
            span.set_attribute("input.value", json.dumps(kwargs, sort_keys=True, default=str))
            result = await session.call_tool(tool_name, arguments=kwargs)
            text_output = _extract_text_content(result)
            span.set_attribute("output.value", text_output)
            span.set_attribute("mcp.is_error", bool(getattr(result, "isError", False)))
            return text_output

    return StructuredTool(
        name=tool_name,
        description=description,
        args_schema=input_schema,
        coroutine=_call,
        metadata=metadata,
    )


async def load_mcp_tools(session: ClientSession) -> list[StructuredTool]:
    """Discover all tools exposed by an initialized MCP session."""
    result = await session.list_tools()
    return [_mcp_tool_to_langchain(session, tool) for tool in result.tools]


async def load_mcp_policy(session: ClientSession, policy_uri: str) -> str:
    """Read the domain policy resource text from an initialized MCP session."""
    result = await session.read_resource(policy_uri)
    text_parts: list[str] = []
    for item in result.contents:
        if isinstance(item, mcp_types.TextResourceContents):
            text_parts.append(item.text)
    if not text_parts:
        raise ValueError(f"MCP resource '{policy_uri}' returned no text contents.")
    return "\n".join(text_parts)


@asynccontextmanager
async def open_mcp_tool_session(
    server_command: str = sys.executable,
    server_args: Sequence[str] = DEFAULT_SERVER_ARGS,
    policy_uri: str = DEFAULT_POLICY_URI,
    env: dict[str, str] | None = None,
) -> AsyncIterator[MCPToolBundle]:
    """Spawn a stdio MCP server, initialize a session, and yield tools + policy."""
    params = StdioServerParameters(
        command=server_command,
        args=list(server_args),
        env=env if env is not None else os.environ.copy(),
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = await load_mcp_tools(session)
            policy = await load_mcp_policy(session, policy_uri)
            yield MCPToolBundle(tools=tools, policy=policy, session=session)
