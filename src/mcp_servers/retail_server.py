"""Standalone stdio MCP server exposing tau2-bench Retail tools and policy."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import mcp.types as types
from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from pydantic import BaseModel

SERVER_NAME = "tau2-retail-mcp"
POLICY_RESOURCE_URI = "tau2://retail/policy"

RETAIL_TOOL_METADATA: dict[str, dict[str, Any]] = {
    "calculate": {
        "risk_tier": "read",
        "read_only_hint": True,
        "destructive_hint": False,
        "required_preconditions": [],
    },
    "find_user_id_by_name_zip": {
        "risk_tier": "read",
        "read_only_hint": True,
        "destructive_hint": False,
        "required_preconditions": [],
    },
    "find_user_id_by_email": {
        "risk_tier": "read",
        "read_only_hint": True,
        "destructive_hint": False,
        "required_preconditions": [],
    },
    "get_user_details": {
        "risk_tier": "read",
        "read_only_hint": True,
        "destructive_hint": False,
        "required_preconditions": [],
    },
    "get_order_details": {
        "risk_tier": "read",
        "read_only_hint": True,
        "destructive_hint": False,
        "required_preconditions": [],
    },
    "get_product_details": {
        "risk_tier": "read",
        "read_only_hint": True,
        "destructive_hint": False,
        "required_preconditions": [],
    },
    "get_item_details": {
        "risk_tier": "read",
        "read_only_hint": True,
        "destructive_hint": False,
        "required_preconditions": [],
    },
    "list_all_product_types": {
        "risk_tier": "read",
        "read_only_hint": True,
        "destructive_hint": False,
        "required_preconditions": [],
    },
    "transfer_to_human_agents": {
        "risk_tier": "read",
        "read_only_hint": False,
        "destructive_hint": False,
        "required_preconditions": [],
    },
    "cancel_pending_order": {
        "risk_tier": "irreversible",
        "read_only_hint": False,
        "destructive_hint": True,
        "required_preconditions": [["get_order_details"]],
    },
    "return_delivered_order_items": {
        "risk_tier": "irreversible",
        "read_only_hint": False,
        "destructive_hint": True,
        "required_preconditions": [["get_order_details"]],
    },
    "exchange_delivered_order_items": {
        "risk_tier": "irreversible",
        "read_only_hint": False,
        "destructive_hint": True,
        "required_preconditions": [["get_order_details"]],
    },
    "modify_pending_order_items": {
        "risk_tier": "irreversible",
        "read_only_hint": False,
        "destructive_hint": True,
        "required_preconditions": [["get_order_details"]],
    },
    "modify_pending_order_address": {
        "risk_tier": "irreversible",
        "read_only_hint": False,
        "destructive_hint": True,
        "required_preconditions": [["get_order_details"]],
    },
    "modify_pending_order_payment": {
        "risk_tier": "irreversible",
        "read_only_hint": False,
        "destructive_hint": True,
        "required_preconditions": [["get_order_details"]],
    },
    "modify_user_address": {
        "risk_tier": "irreversible",
        "read_only_hint": False,
        "destructive_hint": True,
        "required_preconditions": [
            ["get_user_details", "find_user_id_by_email", "find_user_id_by_name_zip"]
        ],
    },
}

_DEFAULT_TOOL_METADATA: dict[str, Any] = {
    "risk_tier": "irreversible",
    "read_only_hint": False,
    "destructive_hint": True,
    "required_preconditions": [],
}

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_LOCAL_DATA_DIR = _PROJECT_ROOT / ".tau2-data" / "data"


def ensure_tau2_data_dir() -> Path | None:
    """Ensure TAU2_DATA_DIR points to local `.tau2-data/data` if not already set."""
    configured = os.getenv("TAU2_DATA_DIR")
    if configured:
        return Path(configured)
    if _DEFAULT_LOCAL_DATA_DIR.exists():
        os.environ["TAU2_DATA_DIR"] = str(_DEFAULT_LOCAL_DATA_DIR)
        return _DEFAULT_LOCAL_DATA_DIR
    return None


def _serialize_tool_output(result: Any) -> str:
    """Convert tau2 tool outputs (strings, Pydantic models, dicts, lists) into text."""
    if isinstance(result, str):
        return result
    if isinstance(result, BaseModel):
        return result.model_dump_json(indent=2)
    if isinstance(result, (dict, list)):
        return json.dumps(result, indent=2, default=str)
    return str(result)


def create_retail_mcp_server() -> Server[Any]:
    """Build an MCP Server wrapping a fresh tau2-bench Retail environment."""
    ensure_tau2_data_dir()
    from tau2.domains.retail.environment import get_environment

    env = get_environment()
    policy_text = env.get_policy()
    mcp_tools: list[types.Tool] = []
    for tool in env.get_tools():
        tool_meta = RETAIL_TOOL_METADATA.get(tool.name, _DEFAULT_TOOL_METADATA)
        mcp_tools.append(
            types.Tool(
                name=tool.name,
                description=(
                    tool.openai_schema.get("function", {}).get("description")
                    or tool.short_desc
                    or tool.name
                ),
                input_schema=tool.openai_schema["function"]["parameters"],
                annotations=types.ToolAnnotations(
                    read_only_hint=tool_meta["read_only_hint"],
                    destructive_hint=tool_meta["destructive_hint"],
                ),
                meta={
                    "risk_tier": tool_meta["risk_tier"],
                    "required_preconditions": tool_meta["required_preconditions"],
                },
            )
        )

    async def handle_list_tools(
        ctx: ServerRequestContext[Any],
        params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=mcp_tools)

    async def handle_call_tool(
        ctx: ServerRequestContext[Any],
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        try:
            result = env.use_tool(params.name, **(params.arguments or {}))
            text = _serialize_tool_output(result)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=text)],
                is_error=False,
            )
        except Exception as exc:
            # Return structured error text so the ReAct agent can self-correct without crashing MCP.
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=f"Tool error ({params.name}): {exc}",
                    )
                ],
                is_error=True,
            )

    async def handle_list_resources(
        ctx: ServerRequestContext[Any],
        params: types.PaginatedRequestParams | None,
    ) -> types.ListResourcesResult:
        return types.ListResourcesResult(
            resources=[
                types.Resource(
                    uri=POLICY_RESOURCE_URI,
                    name="Retail Agent Policy",
                    description="Domain policy rules for the tau2-bench retail agent.",
                    mime_type="text/plain",
                )
            ]
        )

    async def handle_read_resource(
        ctx: ServerRequestContext[Any],
        params: types.ReadResourceRequestParams,
    ) -> types.ReadResourceResult:
        if str(params.uri) != POLICY_RESOURCE_URI:
            raise ValueError(f"Unknown resource URI: {params.uri}")
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=POLICY_RESOURCE_URI,
                    mime_type="text/plain",
                    text=policy_text,
                )
            ]
        )

    return Server(
        SERVER_NAME,
        on_list_tools=handle_list_tools,
        on_call_tool=handle_call_tool,
        on_list_resources=handle_list_resources,
        on_read_resource=handle_read_resource,
    )


async def run_stdio_server() -> None:
    """Run the tau2-bench Retail MCP server over stdio."""
    server = create_retail_mcp_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(run_stdio_server())
