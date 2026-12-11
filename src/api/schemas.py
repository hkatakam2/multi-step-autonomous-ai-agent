"""Request and response schemas for the HITL FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from agent.guardrails import HumanDecision, PendingApproval


class RunRequest(BaseModel):
    """Start a new agent run or continue an existing conversation thread."""

    message: str = Field(min_length=1)
    thread_id: str | None = None
    task_id: str | None = None
    domain: str = "retail"


class DecisionRequest(HumanDecision):
    """Human sign-off decision submitted to resume an interrupted run."""


class MessageSummary(BaseModel):
    """Serialized conversation message for run inspection."""

    role: str
    content: str
    tool_name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class RunResponse(BaseModel):
    """Current state and optional pending HITL approval for a thread."""

    thread_id: str
    status: Literal["completed", "waiting_for_approval", "in_progress"]
    assistant_message: str | None = None
    pending_approval: PendingApproval | None = None
    step_count: int = 0
    completed_tools: list[str] = Field(default_factory=list)
    guardrail_events: list[dict[str, Any]] = Field(default_factory=list)
    messages: list[MessageSummary] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Readiness response for Docker, load balancers, and AWS App Runner."""

    status: Literal["ok", "unavailable"]
    ready: bool
    domain: str
    checkpoint_backend: str
