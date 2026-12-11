"""Deterministic offline tests for Slice 4 OpenTelemetry + OpenInference tracing."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from agent.config import AgentConfig
from agent.graph import build_agent_graph
from agent.mcp_client import open_mcp_tool_session
from agent.observability import (
    annotate_run_span,
    flush_tracing,
    init_tracing,
    shutdown_tracing,
    trace_agent_run,
)
from api.app import _build_run_response, create_app


class FakeToolCallingLLM:
    """Minimal fake LLM supporting bind_tools() and scripted AIMessage responses."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self._index = 0

    def bind_tools(self, tools: list[Any]) -> "FakeToolCallingLLM":
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        if self._index < len(self._responses):
            reply = self._responses[self._index]
            self._index += 1
        else:
            reply = self._responses[-1]
        return reply.model_copy(update={"id": None})


@pytest.fixture()
def memory_exporter():
    exporter = InMemorySpanExporter()
    init_tracing(
        AgentConfig(tracing_enabled=True, phoenix_project_name="test-tau2-retail"),
        span_exporter=exporter,
        force_reconfigure=True,
    )
    yield exporter
    shutdown_tracing()


def test_tracing_disabled_is_noop() -> None:
    shutdown_tracing()
    provider = init_tracing(AgentConfig(tracing_enabled=False))
    assert provider is None


def test_agent_run_emits_nested_spans_and_metadata(
    memory_exporter: InMemorySpanExporter,
) -> None:
    async def _run() -> None:
        fake_llm = FakeToolCallingLLM(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_calc",
                            "name": "calculate",
                            "args": {"expression": "10 + 5"},
                        }
                    ],
                ),
                AIMessage(content="The result is 15."),
            ]
        )
        async with open_mcp_tool_session() as bundle:
            graph = build_agent_graph(
                llm=fake_llm,
                tools=bundle.tools,
                policy=bundle.policy,
                enable_hitl=False,
            )
            with trace_agent_run(
                thread_id="thread-read-1",
                task_id="task-calc-1",
                domain="retail",
                operation="run",
            ) as span:
                result = await graph.ainvoke(
                    {"messages": [HumanMessage(content="What is 10+5?")], "step_count": 0}
                )
                annotate_run_span(
                    span,
                    status="completed",
                    step_count=result["step_count"],
                    completed_tools=result.get("completed_tools", []),
                    guardrail_events=result.get("guardrail_events", []),
                )

    asyncio.run(_run())
    flush_tracing()
    spans = memory_exporter.get_finished_spans()
    names = [s.name for s in spans]

    root_spans = [s for s in spans if s.name == "agent.run"]
    assert len(root_spans) == 1
    root = root_spans[0]
    attrs = dict(root.attributes or {})
    assert attrs["agent.thread_id"] == "thread-read-1"
    assert attrs["agent.task_id"] == "task-calc-1"
    assert attrs["agent.domain"] == "retail"
    assert attrs["session.id"] == "thread-read-1"
    assert attrs["agent.status"] == "completed"
    assert attrs["agent.guardrail_triggered"] is False
    assert "mcp.call_tool.calculate" in names
    assert len(spans) > 2


def test_guardrail_block_emits_guardrail_span_and_flag(
    memory_exporter: InMemorySpanExporter,
) -> None:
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
                AIMessage(content="I need to look up your order details first."),
            ]
        )
        async with open_mcp_tool_session() as bundle:
            graph = build_agent_graph(
                llm=fake_llm,
                tools=bundle.tools,
                policy=bundle.policy,
                enable_hitl=False,
            )
            with trace_agent_run(
                thread_id="thread-guardrail-1",
                task_id="task-guardrail-1",
                domain="retail",
                operation="run",
            ) as span:
                result = await graph.ainvoke(
                    {"messages": [HumanMessage(content="Cancel #W8770097")], "step_count": 0}
                )
                annotate_run_span(
                    span,
                    status="completed",
                    step_count=result["step_count"],
                    completed_tools=result.get("completed_tools", []),
                    guardrail_events=result.get("guardrail_events", []),
                )

    asyncio.run(_run())
    flush_tracing()
    spans = memory_exporter.get_finished_spans()

    guardrail_spans = [s for s in spans if s.name == "guardrail.check"]
    assert len(guardrail_spans) == 1
    g_attrs = dict(guardrail_spans[0].attributes or {})
    assert g_attrs["guardrail.triggered"] is True
    assert g_attrs["guardrail.rule"] == "missing_precondition"
    assert g_attrs["guardrail.tool_name"] == "cancel_pending_order"

    root = [s for s in spans if s.name == "agent.run"][0]
    root_attrs = dict(root.attributes or {})
    assert root_attrs["agent.guardrail_triggered"] is True
    assert "missing_precondition" in str(root_attrs["agent.guardrail_rules"])


def test_hitl_interrupt_and_resume_traces_share_session(
    memory_exporter: InMemorySpanExporter,
) -> None:
    async def _run() -> None:
        fake_llm = FakeToolCallingLLM(
            responses=[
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
                    content="Cancelling order #W8770097 per user request.",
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
                AIMessage(content="Order cancellation processed."),
            ]
        )
        thread_id = "thread-hitl-1"
        run_config = {"configurable": {"thread_id": thread_id}}
        async with open_mcp_tool_session() as bundle:
            graph = build_agent_graph(
                llm=fake_llm,
                tools=bundle.tools,
                policy=bundle.policy,
                checkpointer=MemorySaver(),
                enable_hitl=True,
            )
            with trace_agent_run(
                thread_id=thread_id,
                task_id="task-hitl-1",
                domain="retail",
                operation="run",
            ) as run_span:
                await graph.ainvoke(
                    {"messages": [HumanMessage(content="Cancel #W8770097")], "step_count": 0},
                    config=run_config,
                )
                snap = await graph.aget_state(run_config)
                resp = _build_run_response(thread_id, snap)
                annotate_run_span(
                    run_span,
                    status=resp.status,
                    step_count=resp.step_count,
                    completed_tools=resp.completed_tools,
                    guardrail_events=resp.guardrail_events,
                    pending_tool=(
                        resp.pending_approval.tool_name if resp.pending_approval else None
                    ),
                )

            with trace_agent_run(
                thread_id=thread_id,
                task_id="task-hitl-1",
                domain="retail",
                operation="resume",
                hitl_decision="approve",
            ) as resume_span:
                await graph.ainvoke(
                    Command(resume={"action": "approve", "reason": "Verified"}),
                    config=run_config,
                )
                snap2 = await graph.aget_state(run_config)
                resp2 = _build_run_response(thread_id, snap2)
                annotate_run_span(
                    resume_span,
                    status=resp2.status,
                    step_count=resp2.step_count,
                    completed_tools=resp2.completed_tools,
                    guardrail_events=resp2.guardrail_events,
                    hitl_decision="approve",
                )

    asyncio.run(_run())
    flush_tracing()
    spans = memory_exporter.get_finished_spans()

    run_span = [s for s in spans if s.name == "agent.run"][0]
    resume_span = [s for s in spans if s.name == "agent.resume"][0]
    assert dict(run_span.attributes or {})["agent.status"] == "waiting_for_approval"
    assert dict(run_span.attributes or {})["session.id"] == "thread-hitl-1"
    assert dict(resume_span.attributes or {})["agent.hitl_decision"] == "approve"
    assert dict(resume_span.attributes or {})["session.id"] == "thread-hitl-1"

    interrupt_spans = [s for s in spans if s.name == "hitl.interrupt"]
    assert interrupt_spans
    for s in interrupt_spans:
        assert s.status.status_code != StatusCode.ERROR

    decision_spans = [s for s in spans if s.name == "hitl.decision"]
    assert len(decision_spans) == 1
    assert dict(decision_spans[0].attributes or {})["hitl.decision"] == "approve"


def test_fastapi_propagates_trace_metadata(
    memory_exporter: InMemorySpanExporter,
) -> None:
    fake_llm = FakeToolCallingLLM(
        responses=[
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
                content="Cancelling order #W8770097.",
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
            AIMessage(content="Done."),
        ]
    )

    async def _run_with_client() -> None:
        async with open_mcp_tool_session() as bundle:
            compiled = build_agent_graph(
                llm=fake_llm,
                tools=bundle.tools,
                policy=bundle.policy,
                checkpointer=MemorySaver(),
                enable_hitl=True,
            )
            app = create_app(graph=compiled)
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://test"
                ) as client:
                    start_resp = await client.post(
                        "/runs",
                        json={
                            "message": "Cancel #W8770097",
                            "thread_id": "api-thread-1",
                            "task_id": "api-task-99",
                            "domain": "retail",
                        },
                    )
                    assert start_resp.status_code == 200
                    assert start_resp.json()["status"] == "waiting_for_approval"

                    resume_resp = await client.post(
                        "/runs/api-thread-1/decision",
                        json={"action": "reject", "reason": "Customer changed mind"},
                    )
                    assert resume_resp.status_code == 200
                    assert resume_resp.json()["status"] == "completed"

    asyncio.run(_run_with_client())
    flush_tracing()
    spans = memory_exporter.get_finished_spans()

    run_spans = [s for s in spans if s.name == "agent.run"]
    resume_spans = [s for s in spans if s.name == "agent.resume"]
    assert len(run_spans) == 1
    assert len(resume_spans) == 1

    run_attrs = dict(run_spans[0].attributes or {})
    assert run_attrs["agent.thread_id"] == "api-thread-1"
    assert run_attrs["agent.task_id"] == "api-task-99"
    assert run_attrs["agent.domain"] == "retail"

    resume_attrs = dict(resume_spans[0].attributes or {})
    assert resume_attrs["agent.thread_id"] == "api-thread-1"
    assert resume_attrs["agent.hitl_decision"] == "reject"
    assert resume_attrs["agent.domain"] == "retail"
