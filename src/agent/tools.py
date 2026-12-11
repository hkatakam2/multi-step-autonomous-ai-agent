"""Adapter wrapping tau2-bench Retail environment tools and tasks for LangGraph."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_LOCAL_DATA_DIR = _PROJECT_ROOT / ".tau2-data" / "data"


def ensure_tau2_data_dir() -> Path | None:
    """Ensure TAU2_DATA_DIR is set if the repo's sparse-cloned `.tau2-data/data` exists."""
    configured = os.getenv("TAU2_DATA_DIR")
    if configured:
        return Path(configured)
    if _DEFAULT_LOCAL_DATA_DIR.exists():
        os.environ["TAU2_DATA_DIR"] = str(_DEFAULT_LOCAL_DATA_DIR)
        return _DEFAULT_LOCAL_DATA_DIR
    return None


@dataclass
class RetailEnvironmentBundle:
    """Isolated tau2-bench retail environment, policy text, and LangChain tools."""

    env: Any
    policy: str
    tools: list[StructuredTool]


def _serialize_tool_output(result: Any) -> str:
    """Convert tau2 tool outputs (strings, Pydantic models, dicts, lists) into text."""
    if isinstance(result, str):
        return result
    if isinstance(result, BaseModel):
        return result.model_dump_json(indent=2)
    if isinstance(result, (dict, list)):
        return json.dumps(result, indent=2, default=str)
    return str(result)


def _wrap_tau2_tool(env: Any, tau2_tool: Any) -> StructuredTool:
    """Wrap one tau2 Tool object as a LangChain StructuredTool bound to `env`."""
    tool_name: str = tau2_tool.name
    description: str = (
        tau2_tool.openai_schema.get("function", {}).get("description")
        or tau2_tool.short_desc
        or tool_name
    )
    args_schema = tau2_tool.params

    def _run(**kwargs: Any) -> str:
        try:
            result = env.use_tool(tool_name, **kwargs)
            return _serialize_tool_output(result)
        except Exception as exc:
            # Return structured error text so the ReAct agent can read it and self-correct.
            return f"Tool error ({tool_name}): {exc}"

    return StructuredTool.from_function(
        func=_run,
        name=tool_name,
        description=description,
        args_schema=args_schema,
    )


def load_retail_environment() -> RetailEnvironmentBundle:
    """Create a fresh tau2-bench retail environment and adapt its tools for LangGraph."""
    ensure_tau2_data_dir()
    from tau2.domains.retail.environment import get_environment

    env = get_environment()
    policy = env.get_policy()
    tools = [_wrap_tau2_tool(env, t) for t in env.get_tools()]
    return RetailEnvironmentBundle(env=env, policy=policy, tools=tools)


def load_retail_tasks(limit: int = 5) -> list[Any]:
    """Load the first `limit` retail evaluation tasks from tau2-bench."""
    ensure_tau2_data_dir()
    from tau2.domains.retail.environment import get_tasks

    tasks = get_tasks()
    return list(tasks[:limit])
