"""Domain-agnostic guarded LangGraph ReAct state machine with HITL interrupt()."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agent.guardrails import (
    HumanDecision,
    PendingApproval,
    ToolPolicy,
    canonical_call_signature,
    get_tool_policy,
    validate_tool_args,
    validate_tool_call,
)
from agent.observability import get_tracer
from agent.state import AgentState


def _extract_rationale(message: AIMessage, tool_name: str, args: dict[str, Any]) -> str:
    """Extract human-readable rationale from an AIMessage or synthesize a fallback."""
    content = message.content
    text = ""
    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        parts = [
            block.get("text", "").strip()
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        text = " ".join(p for p in parts if p)
    if text:
        return text
    return f"Agent requested tool '{tool_name}' with args {args}."


def _build_tool_outcome(
    call: dict[str, Any],
    output: str,
    is_error: bool,
) -> tuple[ToolMessage, str, bool]:
    """Build a ToolMessage, canonical signature, and completion flag for a tool run."""
    tool_name = call["name"]
    tool_msg = ToolMessage(
        tool_call_id=call["id"],
        name=tool_name,
        content=output,
    )
    signature = canonical_call_signature(tool_name, call.get("args", {}))
    succeeded = not is_error and not output.startswith(f"Tool error ({tool_name}):")
    return tool_msg, signature, succeeded


def _finalize_tool_results(
    state: AgentState,
    outcomes: list[tuple[ToolMessage, str, bool]],
) -> dict[str, Any]:
    """Aggregate tool execution outcomes into a state update."""
    completed = list(state.get("completed_tools", []))
    signatures = list(state.get("call_signatures", []))
    messages: list[ToolMessage] = []
    for tool_msg, signature, succeeded in outcomes:
        messages.append(tool_msg)
        signatures.append(signature)
        if succeeded and tool_msg.name:
            completed.append(tool_msg.name)
    return {
        "messages": messages,
        "completed_tools": completed,
        "call_signatures": signatures,
        "approved_tool_calls": [],
    }


OPERATIONAL_GUIDANCE = """## Operational Guidelines
- Minimize unnecessary tool calls: do not repeat lookups with identical arguments you already retrieved in this conversation, do not call `list_all_product_types` when you already have the relevant product ID from an order, and only call `calculate` when needed for non-trivial arithmetic.
- Only inspect orders, users, or products directly relevant to the user's request.
- When a user's request violates policy or requires an exception you cannot fulfill, explain the policy clearly and escalate via `transfer_to_human_agents` WITHOUT executing alternative state-changing mutations unless the user explicitly declines escalation and asks you to proceed with the policy-compliant alternative."""


def build_agent_graph(
    llm: Any,
    tools: list[StructuredTool],
    policy: str,
    max_steps: int = 12,
    checkpointer: Any | None = None,
    enable_hitl: bool = True,
    max_identical_calls: int = 2,
    tool_policies: dict[str, ToolPolicy] | None = None,
):
    """Build and compile a bounded, guarded ReAct StateGraph with HITL support."""
    llm_with_tools = llm.bind_tools(tools)
    system_prompt = (
        f"{policy}\n\n{OPERATIONAL_GUIDANCE}" if policy.strip() else OPERATIONAL_GUIDANCE
    )
    system_message = SystemMessage(content=system_prompt)
    tools_by_name = {tool.name: tool for tool in tools}

    def agent_node(state: AgentState) -> dict[str, Any]:
        messages = [system_message, *state["messages"]]
        response = llm_with_tools.invoke(messages)
        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
        }

    def should_continue(state: AgentState) -> Literal["tool_gate", "__end__"]:
        last_message = state["messages"][-1]
        step_count = state.get("step_count", 0)
        if (
            isinstance(last_message, AIMessage)
            and last_message.tool_calls
            and step_count < max_steps
        ):
            return "tool_gate"
        return "__end__"

    def tool_gate_node(state: AgentState) -> dict[str, Any]:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {"approved_tool_calls": []}

        completed_tools = list(state.get("completed_tools", []))
        call_signatures = list(state.get("call_signatures", []))
        events = list(state.get("guardrail_events", []))

        blocked_messages: list[ToolMessage] = []
        approved_calls: list[dict[str, Any]] = []

        tracer = get_tracer("tau2.guardrails")
        for call in last_message.tool_calls:
            tool_name = call["name"]
            tool_call_id = call["id"]
            args = call.get("args") if isinstance(call.get("args"), dict) else {}

            check = validate_tool_call(
                tool_name=tool_name,
                args=args,
                tools_by_name=tools_by_name,
                completed_tools=completed_tools,
                call_signatures=call_signatures,
                policy_overrides=tool_policies,
                max_identical_calls=max_identical_calls,
            )
            if not check.allowed:
                with tracer.start_as_current_span("guardrail.check") as span:
                    span.set_attribute("openinference.span.kind", "GUARDRAIL")
                    span.set_attribute("guardrail.triggered", True)
                    span.set_attribute("guardrail.rule", check.rule or "unknown")
                    span.set_attribute("guardrail.tool_name", tool_name)
                    span.set_attribute("guardrail.reason", check.reason or "")
                blocked_messages.append(
                    ToolMessage(
                        tool_call_id=tool_call_id,
                        name=tool_name,
                        content=f"Guardrail blocked ({check.rule}): {check.reason}",
                    )
                )
                events.append(
                    {
                        "type": "guardrail_blocked",
                        "rule": check.rule,
                        "tool_name": tool_name,
                        "reason": check.reason,
                    }
                )
                continue

            tool = tools_by_name[tool_name]
            effective_policy = get_tool_policy(tool, overrides=tool_policies)

            if effective_policy.risk_tier == "irreversible" and enable_hitl:
                pending = PendingApproval(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    args=args,
                    risk_tier=effective_policy.risk_tier,
                    rationale=_extract_rationale(last_message, tool_name, args),
                )
                with tracer.start_as_current_span("hitl.interrupt") as span:
                    span.set_attribute("openinference.span.kind", "GUARDRAIL")
                    span.set_attribute("hitl.status", "waiting_for_approval")
                    span.set_attribute("hitl.tool_name", tool_name)
                    span.set_attribute("hitl.risk_tier", effective_policy.risk_tier)
                    span.set_attribute("hitl.rationale", pending.rationale)
                raw_decision = interrupt(pending.model_dump())
                decision = HumanDecision.model_validate(raw_decision)
                with tracer.start_as_current_span("hitl.decision") as span:
                    span.set_attribute("openinference.span.kind", "GUARDRAIL")
                    span.set_attribute("hitl.decision", decision.action)
                    span.set_attribute("hitl.tool_name", tool_name)
                    span.set_attribute("hitl.reason", decision.reason or "")
                events.append(
                    {
                        "type": "hitl_decision",
                        "action": decision.action,
                        "tool_name": tool_name,
                        "reason": decision.reason,
                    }
                )

                if decision.action == "approve":
                    approved_calls.append(call)
                elif decision.action == "edit":
                    edited_args = decision.edited_args or {}
                    schema_err = validate_tool_args(tool, edited_args)
                    if schema_err is not None:
                        with tracer.start_as_current_span("guardrail.check") as span:
                            span.set_attribute("openinference.span.kind", "GUARDRAIL")
                            span.set_attribute("guardrail.triggered", True)
                            span.set_attribute("guardrail.rule", "schema_validation")
                            span.set_attribute("guardrail.tool_name", tool_name)
                            span.set_attribute("guardrail.reason", schema_err)
                        blocked_messages.append(
                            ToolMessage(
                                tool_call_id=tool_call_id,
                                name=tool_name,
                                content=(
                                    f"Guardrail blocked (schema_validation): "
                                    f"Edited arguments for '{tool_name}' are invalid: {schema_err}"
                                ),
                            )
                        )
                        events.append(
                            {
                                "type": "guardrail_blocked",
                                "rule": "schema_validation",
                                "tool_name": tool_name,
                                "reason": schema_err,
                            }
                        )
                    else:
                        approved_calls.append({**call, "args": edited_args})
                else:
                    reason_text = decision.reason or "No reason provided"
                    blocked_messages.append(
                        ToolMessage(
                            tool_call_id=tool_call_id,
                            name=tool_name,
                            content=(
                                f"Human reviewer rejected '{tool_name}': {reason_text}. "
                                "Please inform the user or propose an alternative."
                            ),
                        )
                    )
            else:
                approved_calls.append(call)

        return {
            "messages": blocked_messages,
            "approved_tool_calls": approved_calls,
            "guardrail_events": events,
        }

    def route_after_gate(state: AgentState) -> Literal["tools", "agent"]:
        if state.get("approved_tool_calls"):
            return "tools"
        return "agent"

    def _execute_tools_sync(state: AgentState) -> dict[str, Any]:
        outcomes: list[tuple[ToolMessage, str, bool]] = []
        for call in state.get("approved_tool_calls", []):
            tool_name = call["name"]
            tool = tools_by_name[tool_name]
            try:
                output = str(tool.invoke(call.get("args", {})))
                outcomes.append(_build_tool_outcome(call, output, is_error=False))
            except Exception as exc:
                outcomes.append(
                    _build_tool_outcome(
                        call, f"Tool error ({tool_name}): {exc}", is_error=True
                    )
                )
        return _finalize_tool_results(state, outcomes)

    async def _execute_tools_async(state: AgentState) -> dict[str, Any]:
        outcomes: list[tuple[ToolMessage, str, bool]] = []
        for call in state.get("approved_tool_calls", []):
            tool_name = call["name"]
            tool = tools_by_name[tool_name]
            try:
                output = str(await tool.ainvoke(call.get("args", {})))
                outcomes.append(_build_tool_outcome(call, output, is_error=False))
            except Exception as exc:
                outcomes.append(
                    _build_tool_outcome(
                        call, f"Tool error ({tool_name}): {exc}", is_error=True
                    )
                )
        return _finalize_tool_results(state, outcomes)

    tools_node = RunnableLambda(
        func=_execute_tools_sync,
        afunc=_execute_tools_async,
    )

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tool_gate", tool_gate_node)
    workflow.add_node("tools", tools_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tool_gate": "tool_gate", "__end__": END},
    )
    workflow.add_conditional_edges(
        "tool_gate",
        route_after_gate,
        {"tools": "tools", "agent": "agent"},
    )
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer)


# Backwards-compatible alias for Slice 1 tests/callers.
build_retail_agent_graph = build_agent_graph
