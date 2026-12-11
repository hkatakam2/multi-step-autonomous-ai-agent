"""Isolated MCP-backed multi-turn evaluation runner for tau2-bench Retail."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel

from agent.graph import build_agent_graph
from agent.mcp_client import (
    DEFAULT_POLICY_URI,
    DEFAULT_SERVER_ARGS,
    open_mcp_tool_session,
)
from agent.observability import annotate_run_span, flush_tracing, trace_agent_run
from api.app import _build_run_response, _extract_pending_approval
from evals.dataset import format_user_scenario
from evals.metrics import (
    EvalSummary,
    TrialResult,
    aggregate_eval_results,
    extract_executed_tool_calls,
    grade_trial,
    render_summary_markdown,
)
from evals.user_simulator import UserSimulator


class EvalRunArtifact(BaseModel):
    """Serializable artifact written to `eval_results/<tag>/results.json`."""

    summary: EvalSummary
    trials: list[TrialResult]


async def run_single_trial(
    *,
    task: Any,
    trial_idx: int,
    agent_llm: Any,
    user_llm: Any | None = None,
    user_simulator: Any | None = None,
    tag: str = "baseline",
    max_steps: int = 12,
    max_user_turns: int = 10,
    domain: str = "retail",
    server_command: str = sys.executable,
    server_args: Sequence[str] = DEFAULT_SERVER_ARGS,
    policy_uri: str = DEFAULT_POLICY_URI,
    max_hitl_resumes_per_turn: int = 5,
) -> TrialResult:
    """Run one `(task, trial_idx)` end-to-end against a fresh stdio MCP server."""
    task_id = str(getattr(task, "id", "unknown"))
    thread_id = f"eval-{tag}-t{task_id}-r{trial_idx}-{uuid4().hex[:6]}"
    run_config = {"configurable": {"thread_id": thread_id}}

    simulator = (
        user_simulator
        if user_simulator is not None
        else UserSimulator(
            llm=user_llm if user_llm is not None else agent_llm,
            task_scenario=format_user_scenario(task),
            max_turns=max_user_turns,
        )
    )

    messages: list[BaseMessage] = []
    guardrail_events: list[dict[str, Any]] = []
    hitl_decisions: list[str] = []
    total_steps = 0
    turns = 0
    error_text: str | None = None
    last_status = "completed"
    last_completed_tools: list[str] = []
    last_pending_tool: str | None = None

    with trace_agent_run(
        thread_id=thread_id,
        task_id=task_id,
        domain=domain,
        operation="eval",
        extra_metadata={"eval_tag": tag, "trial_idx": trial_idx},
    ) as span:
        try:
            async with open_mcp_tool_session(
                server_command=server_command,
                server_args=server_args,
                policy_uri=policy_uri,
            ) as bundle:
                graph = build_agent_graph(
                    llm=agent_llm,
                    tools=bundle.tools,
                    policy=bundle.policy,
                    max_steps=max_steps,
                    checkpointer=MemorySaver(),
                    enable_hitl=True,
                )

                current_user_msg = await simulator.generate_initial_message()
                for _ in range(max_user_turns):
                    turns += 1
                    await graph.ainvoke(
                        {
                            "messages": [HumanMessage(content=current_user_msg)],
                            "step_count": 0,
                        },
                        config=run_config,
                    )
                    snapshot = await graph.aget_state(run_config)

                    resumes = 0
                    while (
                        _extract_pending_approval(snapshot) is not None
                        and resumes < max_hitl_resumes_per_turn
                    ):
                        resumes += 1
                        hitl_decisions.append("approve")
                        await graph.ainvoke(
                            Command(
                                resume={
                                    "action": "approve",
                                    "reason": "Auto-approved in eval mode",
                                }
                            ),
                            config=run_config,
                        )
                        snapshot = await graph.aget_state(run_config)

                    values = snapshot.values or {}
                    messages = list(values.get("messages", []))
                    guardrail_events = list(values.get("guardrail_events", []))
                    total_steps += int(values.get("step_count", 0))

                    response = _build_run_response(thread_id, snapshot)
                    last_status = response.status
                    last_completed_tools = list(response.completed_tools)
                    last_pending_tool = (
                        response.pending_approval.tool_name
                        if response.pending_approval
                        else None
                    )

                    executed_so_far = extract_executed_tool_calls(messages)
                    if any(
                        c.name == "transfer_to_human_agents" and c.succeeded
                        for c in executed_so_far
                    ):
                        break

                    if response.status != "completed":
                        break

                    agent_reply = response.assistant_message or ""
                    if not agent_reply or turns >= max_user_turns:
                        break

                    next_user_msg, is_done = await simulator.respond(agent_reply)
                    if is_done or not next_user_msg:
                        break
                    current_user_msg = next_user_msg
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"

        result = grade_trial(
            task=task,
            trial_idx=trial_idx,
            thread_id=thread_id,
            messages=messages,
            turns=turns,
            steps=total_steps,
            guardrail_events=guardrail_events,
            hitl_decisions=hitl_decisions,
            error=error_text,
        )

        annotate_run_span(
            span,
            status="error" if error_text else last_status,
            step_count=total_steps,
            completed_tools=last_completed_tools,
            guardrail_events=guardrail_events,
            hitl_decision=hitl_decisions[-1] if hitl_decisions else None,
            pending_tool=last_pending_tool,
        )
        span.set_attribute("eval.tag", tag)
        span.set_attribute("eval.trial_idx", trial_idx)
        span.set_attribute("eval.passed", result.passed)
        span.set_attribute("eval.db_match", result.db_match)
        span.set_attribute("eval.communicate_match", result.communicate_match)
        span.set_attribute("eval.escalation_outcome", result.escalation_outcome)
        span.set_attribute("eval.failure_category", result.failure_category)

    return result


async def run_eval_suite(
    *,
    tasks: Sequence[Any],
    agent_llm: Any,
    user_llm: Any | None = None,
    k: int = 3,
    tag: str = "baseline",
    max_steps: int = 12,
    max_user_turns: int = 10,
    domain: str = "retail",
    output_dir: str | Path = "eval_results",
    verbose: bool = True,
) -> tuple[EvalSummary, list[TrialResult], Path]:
    """Run `k` isolated MCP trials per task, persist artifacts, and return summary."""
    trials: list[TrialResult] = []
    total_runs = len(tasks) * k
    completed_runs = 0

    for task in tasks:
        task_id = str(getattr(task, "id", "unknown"))
        for trial_idx in range(k):
            result = await run_single_trial(
                task=task,
                trial_idx=trial_idx,
                agent_llm=agent_llm,
                user_llm=user_llm,
                tag=tag,
                max_steps=max_steps,
                max_user_turns=max_user_turns,
                domain=domain,
            )
            trials.append(result)
            completed_runs += 1
            if verbose:
                status_label = "PASS" if result.passed else f"FAIL ({result.failure_category})"
                print(
                    f"[{completed_runs}/{total_runs}] task={task_id} trial={trial_idx + 1}/{k} "
                    f"-> {status_label} | db={result.db_match} comm={result.communicate_match} "
                    f"esc={result.escalation_outcome} turns={result.turns} steps={result.steps}"
                )

    flush_tracing()

    summary = aggregate_eval_results(tag=tag, trials=trials, k=k)
    summary_md = render_summary_markdown(summary)

    run_dir = Path(output_dir) / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    artifact = EvalRunArtifact(summary=summary, trials=trials)
    (run_dir / "results.json").write_text(
        json.dumps(artifact.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    return summary, trials, run_dir
