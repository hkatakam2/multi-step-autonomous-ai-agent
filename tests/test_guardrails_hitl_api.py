"""Deterministic tests for Slice 3: risk tiering, guardrails, HITL, and FastAPI."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agent.graph import build_agent_graph
from agent.mcp_client import open_mcp_tool_session
from api.app import create_app

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"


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


def _cancellation_script(final_text: str) -> list[AIMessage]:
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_lookup",
                    "name": "get_order_details",
                    "args": {"order_id": "#W8770097"},
                }
            ],
        ),
        AIMessage(
            content="Cancelling order #W8770097 as requested by the customer.",
            tool_calls=[
                {
                    "id": "call_cancel",
                    "name": "cancel_pending_order",
                    "args": {
                        "order_id": "#W8770097",
                        "reason": "no longer needed",
                    },
                }
            ],
        ),
        AIMessage(content=final_text),
    ]


def test_mcp_tools_expose_risk_tiers_and_preconditions() -> None:
    expected_irreversible = {
        "cancel_pending_order",
        "return_delivered_order_items",
        "exchange_delivered_order_items",
        "modify_pending_order_items",
        "modify_pending_order_address",
        "modify_pending_order_payment",
        "modify_user_address",
    }
    expected_read = {
        "calculate",
        "find_user_id_by_name_zip",
        "find_user_id_by_email",
        "get_user_details",
        "get_order_details",
        "get_product_details",
        "get_item_details",
        "list_all_product_types",
        "transfer_to_human_agents",
    }

    async def _run() -> None:
        async with open_mcp_tool_session() as bundle:
            by_name = {tool.name: tool for tool in bundle.tools}
            assert set(by_name) == expected_irreversible | expected_read

            for name in expected_irreversible:
                meta = by_name[name].metadata or {}
                assert meta.get("risk_tier") == "irreversible"
                assert meta.get("required_preconditions")

            for name in expected_read:
                meta = by_name[name].metadata or {}
                assert meta.get("risk_tier") == "read"
                assert meta.get("required_preconditions") == []

            assert by_name["cancel_pending_order"].metadata["required_preconditions"] == [
                ["get_order_details"]
            ]

    asyncio.run(_run())


def test_guardrail_blocks_write_without_precondition() -> None:
    async def _run() -> None:
        fake_llm = FakeToolCallingLLM(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_cancel_early",
                            "name": "cancel_pending_order",
                            "args": {
                                "order_id": "#W8770097",
                                "reason": "no longer needed",
                            },
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_check_order",
                            "name": "get_order_details",
                            "args": {"order_id": "#W8770097"},
                        }
                    ],
                ),
                AIMessage(content="Checked order #W8770097 first."),
            ]
        )

        async with open_mcp_tool_session() as bundle:
            graph = build_agent_graph(
                llm=fake_llm,
                tools=bundle.tools,
                policy=bundle.policy,
                max_steps=6,
                enable_hitl=True,
            )
            result = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="Cancel order #W8770097")],
                    "step_count": 0,
                }
            )

        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 2
        assert "missing_precondition" in tool_messages[0].content
        assert '"status": "pending"' in tool_messages[1].content
        assert "cancel_pending_order" not in result.get("completed_tools", [])
        assert any(
            ev.get("rule") == "missing_precondition"
            for ev in result.get("guardrail_events", [])
        )

    asyncio.run(_run())


def test_guardrail_blocks_invalid_schema_and_duplicate_calls() -> None:
    async def _run() -> None:
        fake_llm = FakeToolCallingLLM(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_bad_schema",
                            "name": "cancel_pending_order",
                            "args": {"order_id": "#W8770097"},  # missing 'reason'
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_dup_1",
                            "name": "list_all_product_types",
                            "args": {},
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_dup_2",
                            "name": "list_all_product_types",
                            "args": {},
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_dup_3",
                            "name": "list_all_product_types",
                            "args": {},
                        }
                    ],
                ),
                AIMessage(content="Stopped after guardrail feedback."),
            ]
        )

        async with open_mcp_tool_session() as bundle:
            graph = build_agent_graph(
                llm=fake_llm,
                tools=bundle.tools,
                policy=bundle.policy,
                max_steps=8,
                max_identical_calls=2,
            )
            result = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="Test guardrails")],
                    "step_count": 0,
                }
            )

        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert "schema_validation" in tool_messages[0].content
        assert "duplicate_tool_call" in tool_messages[-1].content
        rules = [ev.get("rule") for ev in result.get("guardrail_events", [])]
        assert "schema_validation" in rules
        assert "duplicate_tool_call" in rules

    asyncio.run(_run())


def test_fastapi_hitl_approve_flow(tmp_path: Path) -> None:
    fake_llm = FakeToolCallingLLM(
        responses=_cancellation_script("Order #W8770097 has been cancelled.")
    )
    app = create_app(
        llm=fake_llm,
        checkpoint_db_path=tmp_path / "approve.sqlite",
    )

    with TestClient(app) as client:
        start_resp = client.post(
            "/runs",
            json={"message": "Cancel my pending order #W8770097"},
        )
        assert start_resp.status_code == 200
        start_data = start_resp.json()
        thread_id = start_data["thread_id"]

        assert start_data["status"] == "waiting_for_approval"
        assert start_data["pending_approval"]["tool_name"] == "cancel_pending_order"
        assert start_data["pending_approval"]["args"] == {
            "order_id": "#W8770097",
            "reason": "no longer needed",
        }
        assert "Cancelling order #W8770097" in start_data["pending_approval"]["rationale"]

        # Starting another turn on a paused thread should return 409 Conflict.
        conflict_resp = client.post(
            "/runs",
            json={"thread_id": thread_id, "message": "Hello?"},
        )
        assert conflict_resp.status_code == 409

        inspect_resp = client.get(f"/runs/{thread_id}")
        assert inspect_resp.status_code == 200
        assert inspect_resp.json()["pending_approval"] == start_data["pending_approval"]

        approve_resp = client.post(
            f"/runs/{thread_id}/decision",
            json={"action": "approve"},
        )
        assert approve_resp.status_code == 200
        final_data = approve_resp.json()

        assert final_data["status"] == "completed"
        assert final_data["pending_approval"] is None
        assert final_data["assistant_message"] == "Order #W8770097 has been cancelled."
        assert "cancel_pending_order" in final_data["completed_tools"]
        cancel_tool_msgs = [
            m
            for m in final_data["messages"]
            if m["role"] == "tool" and m["tool_name"] == "cancel_pending_order"
        ]
        assert len(cancel_tool_msgs) == 1
        assert '"status": "cancelled"' in cancel_tool_msgs[0]["content"]

        # Submitting another decision after completion should return 409 Conflict.
        post_done_resp = client.post(
            f"/runs/{thread_id}/decision",
            json={"action": "approve"},
        )
        assert post_done_resp.status_code == 409


def test_fastapi_hitl_reject_flow(tmp_path: Path) -> None:
    fake_llm = FakeToolCallingLLM(
        responses=_cancellation_script(
            "Understood—I did not cancel order #W8770097 because you chose to keep it."
        )
    )
    app = create_app(
        llm=fake_llm,
        checkpoint_db_path=tmp_path / "reject.sqlite",
    )

    with TestClient(app) as client:
        start_resp = client.post(
            "/runs",
            json={"message": "Cancel order #W8770097"},
        )
        assert start_resp.status_code == 200
        thread_id = start_resp.json()["thread_id"]
        assert start_resp.json()["status"] == "waiting_for_approval"

        reject_resp = client.post(
            f"/runs/{thread_id}/decision",
            json={"action": "reject", "reason": "Customer requested to keep order"},
        )
        assert reject_resp.status_code == 200
        final_data = reject_resp.json()

        assert final_data["status"] == "completed"
        assert "cancel_pending_order" not in final_data["completed_tools"]
        assert "did not cancel" in (final_data["assistant_message"] or "")
        rejected_msgs = [
            m
            for m in final_data["messages"]
            if m["role"] == "tool" and m["tool_name"] == "cancel_pending_order"
        ]
        assert len(rejected_msgs) == 1
        assert "Human reviewer rejected 'cancel_pending_order'" in rejected_msgs[0]["content"]
        assert "Customer requested to keep order" in rejected_msgs[0]["content"]


def test_fastapi_hitl_edit_flow_and_404(tmp_path: Path) -> None:
    fake_llm = FakeToolCallingLLM(
        responses=_cancellation_script(
            "Order #W8770097 was cancelled with reason: ordered by mistake."
        )
    )
    app = create_app(
        llm=fake_llm,
        checkpoint_db_path=tmp_path / "edit.sqlite",
    )

    with TestClient(app) as client:
        missing_resp = client.get("/runs/unknown-thread-id")
        assert missing_resp.status_code == 404

        start_resp = client.post(
            "/runs",
            json={"message": "Cancel order #W8770097"},
        )
        assert start_resp.status_code == 200
        thread_id = start_resp.json()["thread_id"]

        edit_resp = client.post(
            f"/runs/{thread_id}/decision",
            json={
                "action": "edit",
                "edited_args": {
                    "order_id": "#W8770097",
                    "reason": "ordered by mistake",
                },
            },
        )
        assert edit_resp.status_code == 200
        final_data = edit_resp.json()

        assert final_data["status"] == "completed"
        assert "cancel_pending_order" in final_data["completed_tools"]
        cancel_msgs = [
            m
            for m in final_data["messages"]
            if m["role"] == "tool" and m["tool_name"] == "cancel_pending_order"
        ]
        assert len(cancel_msgs) == 1
        assert '"cancel_reason": "ordered by mistake"' in cancel_msgs[0]["content"]


def test_slice3_modules_are_decoupled_from_tau2() -> None:
    for rel_path in (
        "agent/guardrails.py",
        "agent/checkpointer.py",
        "agent/graph.py",
        "agent/mcp_client.py",
        "api/app.py",
        "api/schemas.py",
    ):
        source = (_SRC_DIR / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.append(node.module)

        for mod in imported_modules:
            assert not mod.startswith("tau2"), f"{rel_path} must not import {mod}"
            assert not mod.startswith("agent.tools"), f"{rel_path} must not import {mod}"
