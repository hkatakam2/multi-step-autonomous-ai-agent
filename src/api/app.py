"""Thin FastAPI application wrapping the guarded LangGraph + MCP agent."""

from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from agent.checkpointer import open_checkpointer, resolve_checkpoint_backend
from agent.config import build_chat_model, load_config
from agent.guardrails import PendingApproval
from agent.graph import build_agent_graph
from agent.mcp_client import open_mcp_tool_session
from agent.observability import annotate_run_span, init_tracing, shutdown_tracing, trace_agent_run
from api.schemas import (
    DecisionRequest,
    HealthResponse,
    MessageSummary,
    RunRequest,
    RunResponse,
)


def _content_to_text(content: Any) -> str:
    """Normalize LangChain message content (string or content blocks) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(str(block))
        return "\n".join(p for p in parts if p)
    return str(content)


def _message_to_summary(message: BaseMessage) -> MessageSummary:
    """Convert a LangChain BaseMessage into an API-friendly summary."""
    content_text = _content_to_text(message.content)
    if isinstance(message, HumanMessage):
        return MessageSummary(role="user", content=content_text)
    if isinstance(message, AIMessage):
        return MessageSummary(
            role="assistant",
            content=content_text,
            tool_calls=list(message.tool_calls) if message.tool_calls else None,
        )
    if isinstance(message, ToolMessage):
        return MessageSummary(
            role="tool",
            content=content_text,
            tool_name=message.name,
        )
    return MessageSummary(role=message.type, content=content_text)


def _extract_pending_approval(snapshot: Any) -> PendingApproval | None:
    """Extract the active HITL PendingApproval from a LangGraph StateSnapshot."""
    for task in getattr(snapshot, "tasks", ()) or ():
        interrupts = getattr(task, "interrupts", ()) or ()
        if interrupts:
            return PendingApproval.model_validate(interrupts[0].value)
    return None


def _build_run_response(thread_id: str, snapshot: Any) -> RunResponse:
    """Serialize a LangGraph StateSnapshot into a RunResponse."""
    values = snapshot.values or {}
    raw_messages: list[BaseMessage] = list(values.get("messages", []))
    messages = [_message_to_summary(msg) for msg in raw_messages]

    pending_approval = _extract_pending_approval(snapshot)
    if pending_approval is not None:
        status = "waiting_for_approval"
    elif not getattr(snapshot, "next", ()):
        status = "completed"
    else:
        status = "in_progress"

    assistant_message: str | None = None
    for msg in reversed(raw_messages):
        if isinstance(msg, AIMessage):
            text = _content_to_text(msg.content).strip()
            if text:
                assistant_message = text
                break

    return RunResponse(
        thread_id=thread_id,
        status=status,
        assistant_message=assistant_message,
        pending_approval=pending_approval,
        step_count=int(values.get("step_count", 0)),
        completed_tools=list(values.get("completed_tools", [])),
        guardrail_events=list(values.get("guardrail_events", [])),
        messages=messages,
    )


def _thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def create_app(
    graph: Any | None = None,
    llm: Any | None = None,
    checkpoint_db_path: str | Path | None = None,
    checkpoint_db_url: str | None = None,
) -> FastAPI:
    """Create the FastAPI app with optional injected graph/LLM/checkpointer for tests."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if graph is not None:
            app_instance.state.graph = graph
            app_instance.state.domain = "retail"
            app_instance.state.checkpoint_backend = "injected"
            yield
            return

        config = load_config()
        resolved_llm = llm if llm is not None else build_chat_model(config)
        db_url = (
            checkpoint_db_url
            if checkpoint_db_url is not None
            else config.checkpoint_db_url
        )
        db_path = checkpoint_db_path or config.checkpoint_db_path
        init_tracing(config)
        app_instance.state.domain = config.domain
        app_instance.state.checkpoint_backend = resolve_checkpoint_backend(db_url)

        try:
            async with AsyncExitStack() as stack:
                checkpointer = await stack.enter_async_context(
                    open_checkpointer(
                        checkpoint_db_url=db_url,
                        checkpoint_db_path=db_path,
                    )
                )
                bundle = await stack.enter_async_context(open_mcp_tool_session())
                app_instance.state.graph = build_agent_graph(
                    llm=resolved_llm,
                    tools=bundle.tools,
                    policy=bundle.policy,
                    max_steps=config.max_steps,
                    checkpointer=checkpointer,
                )
                yield
        finally:
            shutdown_tracing()

    app_instance = FastAPI(
        title="Guarded Retail ReAct Agent API",
        version="0.1.0",
        description="Thin HITL API for starting, inspecting, and approving agent runs.",
        lifespan=lifespan,
    )

    @app_instance.get("/health", response_model=HealthResponse)
    async def health_check(request: Request) -> HealthResponse | JSONResponse:
        ready = getattr(request.app.state, "graph", None) is not None
        domain = getattr(request.app.state, "domain", "retail")
        backend = getattr(request.app.state, "checkpoint_backend", "unknown")
        if not ready:
            return JSONResponse(
                status_code=503,
                content=HealthResponse(
                    status="unavailable",
                    ready=False,
                    domain=domain,
                    checkpoint_backend=backend,
                ).model_dump(),
            )
        return HealthResponse(
            status="ok",
            ready=True,
            domain=domain,
            checkpoint_backend=backend,
        )

    @app_instance.post("/runs", response_model=RunResponse)
    async def start_or_continue_run(
        req: RunRequest,
        request: Request,
    ) -> RunResponse:
        compiled_graph = request.app.state.graph
        thread_id = req.thread_id or uuid4().hex
        run_config = _thread_config(thread_id)

        existing = await compiled_graph.aget_state(run_config)
        if _extract_pending_approval(existing) is not None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Thread '{thread_id}' is waiting for approval. "
                    "Submit a decision to POST /runs/{thread_id}/decision."
                ),
            )

        with trace_agent_run(
            thread_id=thread_id,
            task_id=req.task_id,
            domain=req.domain,
            operation="run",
        ) as span:
            await compiled_graph.ainvoke(
                {"messages": [HumanMessage(content=req.message)], "step_count": 0},
                config=run_config,
            )
            snapshot = await compiled_graph.aget_state(run_config)
            response = _build_run_response(thread_id, snapshot)
            annotate_run_span(
                span,
                status=response.status,
                step_count=response.step_count,
                completed_tools=response.completed_tools,
                guardrail_events=response.guardrail_events,
                pending_tool=(
                    response.pending_approval.tool_name
                    if response.pending_approval
                    else None
                ),
            )
            return response

    @app_instance.get("/runs/{thread_id}", response_model=RunResponse)
    async def get_run_state(thread_id: str, request: Request) -> RunResponse:
        compiled_graph = request.app.state.graph
        snapshot = await compiled_graph.aget_state(_thread_config(thread_id))
        if not snapshot.values:
            raise HTTPException(status_code=404, detail=f"Run '{thread_id}' not found.")
        return _build_run_response(thread_id, snapshot)

    @app_instance.post("/runs/{thread_id}/decision", response_model=RunResponse)
    async def submit_decision(
        thread_id: str,
        req: DecisionRequest,
        request: Request,
    ) -> RunResponse:
        compiled_graph = request.app.state.graph
        run_config = _thread_config(thread_id)
        snapshot = await compiled_graph.aget_state(run_config)
        if not snapshot.values:
            raise HTTPException(status_code=404, detail=f"Run '{thread_id}' not found.")
        if _extract_pending_approval(snapshot) is None:
            raise HTTPException(
                status_code=409,
                detail=f"Run '{thread_id}' is not waiting for approval.",
            )

        domain = getattr(request.app.state, "domain", "retail")
        with trace_agent_run(
            thread_id=thread_id,
            domain=domain,
            operation="resume",
            hitl_decision=req.action,
        ) as span:
            await compiled_graph.ainvoke(
                Command(resume=req.model_dump()),
                config=run_config,
            )
            updated = await compiled_graph.aget_state(run_config)
            response = _build_run_response(thread_id, updated)
            annotate_run_span(
                span,
                status=response.status,
                step_count=response.step_count,
                completed_tools=response.completed_tools,
                guardrail_events=response.guardrail_events,
                hitl_decision=req.action,
                pending_tool=(
                    response.pending_approval.tool_name
                    if response.pending_approval
                    else None
                ),
            )
            return response

    return app_instance


app = create_app()
