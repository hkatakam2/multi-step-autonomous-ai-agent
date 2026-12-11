"""Deterministic pre-execution guardrails and HITL contracts (domain-agnostic)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

import jsonschema
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError, model_validator

RiskTier = Literal["read", "irreversible"]


class ToolPolicy(BaseModel):
    """Risk tier and precondition policy for a single tool."""

    risk_tier: RiskTier = "read"
    required_preconditions: list[list[str]] = Field(default_factory=list)


class GuardrailResult(BaseModel):
    """Outcome of deterministic guardrail checks on a proposed tool call."""

    allowed: bool
    rule: str | None = None
    reason: str | None = None


class PendingApproval(BaseModel):
    """Payload surfaced by `interrupt()` when an irreversible tool awaits sign-off."""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    risk_tier: RiskTier
    rationale: str


class HumanDecision(BaseModel):
    """Operator sign-off decision used to resume an interrupted run."""

    action: Literal["approve", "reject", "edit"]
    reason: str | None = None
    edited_args: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_edited_args(self) -> "HumanDecision":
        if self.action == "edit" and self.edited_args is None:
            raise ValueError("edited_args must be provided when action is 'edit'.")
        return self


def get_tool_policy(
    tool: StructuredTool,
    overrides: dict[str, ToolPolicy] | None = None,
) -> ToolPolicy:
    """Resolve effective ToolPolicy from explicit overrides or tool metadata."""
    if overrides and tool.name in overrides:
        return overrides[tool.name]
    meta = tool.metadata or {}
    return ToolPolicy(
        risk_tier=meta.get("risk_tier", "read"),
        required_preconditions=meta.get("required_preconditions", []),
    )


def canonical_call_signature(tool_name: str, args: dict[str, Any]) -> str:
    """Build a deterministic signature for duplicate-call loop detection."""
    return f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"


def validate_tool_args(tool: StructuredTool, args: Any) -> str | None:
    """Validate proposed tool arguments against the tool's schema, if present."""
    if not isinstance(args, dict):
        return f"Arguments for '{tool.name}' must be an object, got {type(args).__name__}."

    schema = tool.args_schema
    if schema is None:
        return None

    if isinstance(schema, dict):
        validator = jsonschema.Draft7Validator(schema)
        errors = sorted(validator.iter_errors(args), key=lambda err: list(err.path))
        if errors:
            return "; ".join(err.message for err in errors[:3])
        return None

    if isinstance(schema, type) and issubclass(schema, BaseModel):
        try:
            schema.model_validate(args)
        except ValidationError as exc:
            return "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'input'}: {err['msg']}"
                for err in exc.errors()[:3]
            )
        return None

    return None


def validate_tool_call(
    tool_name: str,
    args: dict[str, Any],
    tools_by_name: dict[str, StructuredTool],
    completed_tools: Sequence[str],
    call_signatures: Sequence[str],
    policy_overrides: dict[str, ToolPolicy] | None = None,
    max_identical_calls: int = 2,
) -> GuardrailResult:
    """Run all deterministic pre-execution checks on a single tool call."""
    tool = tools_by_name.get(tool_name)
    if tool is None:
        return GuardrailResult(
            allowed=False,
            rule="unknown_tool",
            reason=f"Tool '{tool_name}' is not registered.",
        )

    schema_error = validate_tool_args(tool, args)
    if schema_error is not None:
        return GuardrailResult(
            allowed=False,
            rule="schema_validation",
            reason=f"Invalid arguments for '{tool_name}': {schema_error}",
        )

    policy = get_tool_policy(tool, overrides=policy_overrides)
    completed_set = set(completed_tools)
    for any_of_group in policy.required_preconditions:
        if any_of_group and not (completed_set & set(any_of_group)):
            options = " or ".join(any_of_group)
            return GuardrailResult(
                allowed=False,
                rule="missing_precondition",
                reason=(
                    f"Cannot execute '{tool_name}' before running required lookup: "
                    f"{options}."
                ),
            )

    signature = canonical_call_signature(tool_name, args)
    if call_signatures.count(signature) >= max_identical_calls:
        return GuardrailResult(
            allowed=False,
            rule="duplicate_tool_call",
            reason=(
                f"Blocked repeated identical call to '{tool_name}' "
                f"(limit={max_identical_calls})."
            ),
        )

    return GuardrailResult(allowed=True)
