"""Run a batch of tau2-bench Retail tasks (and optional demos) with Arize Phoenix tracing."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_retail_cli import DEMO_SCENARIOS  # noqa: E402

from agent.config import build_chat_model, load_config  # noqa: E402
from agent.graph import build_agent_graph  # noqa: E402
from agent.mcp_client import open_mcp_tool_session  # noqa: E402
from agent.observability import (  # noqa: E402
    annotate_run_span,
    init_tracing,
    shutdown_tracing,
    trace_agent_run,
)
from agent.tools import load_retail_tasks  # noqa: E402
from api.app import _build_run_response, _extract_pending_approval  # noqa: E402


async def _run_one_task(
    graph: Any,
    *,
    task_id: str,
    prompt: str,
    domain: str,
    auto_decision: str,
) -> dict[str, Any]:
    """Execute one task end-to-end, handling up to 3 HITL interrupts automatically."""
    thread_id = f"trace-{task_id}-{uuid4().hex[:6]}"
    run_config = {"configurable": {"thread_id": thread_id}}
    hitl_decisions: list[str] = []

    with trace_agent_run(
        thread_id=thread_id,
        task_id=task_id,
        domain=domain,
        operation="run",
    ) as span:
        await graph.ainvoke(
            {"messages": [HumanMessage(content=prompt)], "step_count": 0},
            config=run_config,
        )
        snapshot = await graph.aget_state(run_config)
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

    resumes = 0
    while _extract_pending_approval(snapshot) is not None and resumes < 3:
        resumes += 1
        hitl_decisions.append(auto_decision)
        with trace_agent_run(
            thread_id=thread_id,
            task_id=task_id,
            domain=domain,
            operation="resume",
            hitl_decision=auto_decision,
        ) as resume_span:
            await graph.ainvoke(
                Command(
                    resume={
                        "action": auto_decision,
                        "reason": "Auto-decision in trace batch",
                    }
                ),
                config=run_config,
            )
            snapshot = await graph.aget_state(run_config)
            response = _build_run_response(thread_id, snapshot)
            annotate_run_span(
                resume_span,
                status=response.status,
                step_count=response.step_count,
                completed_tools=response.completed_tools,
                guardrail_events=response.guardrail_events,
                hitl_decision=auto_decision,
                pending_tool=(
                    response.pending_approval.tool_name
                    if response.pending_approval
                    else None
                ),
            )

    guardrail_triggered = any(
        event.get("type") == "guardrail_blocked"
        for event in response.guardrail_events
    )
    return {
        "task_id": task_id,
        "thread_id": thread_id,
        "status": response.status,
        "steps": response.step_count,
        "tools": response.completed_tools,
        "guardrail_triggered": guardrail_triggered,
        "hitl_decisions": hitl_decisions,
    }


async def run_batch(
    *,
    num_tasks: int,
    auto_decision: str,
    include_demo: bool,
) -> list[dict[str, Any]]:
    """Run a batch of tau2-bench tasks (and optional demos) with tracing enabled."""
    config = load_config()
    llm = build_chat_model(config)
    init_tracing(config, batch=False)

    work_items: list[tuple[str, str]] = []
    if include_demo:
        for scenario in DEMO_SCENARIOS:
            work_items.append((scenario["id"], scenario["prompt"]))

    tasks = load_retail_tasks(limit=num_tasks)
    for task in tasks:
        instructions = task.user_scenario.instructions
        prompt = (
            f"{instructions.known_info}\n"
            f"Request: {instructions.reason_for_call}"
        ).strip()
        work_items.append((str(task.id), prompt))

    results: list[dict[str, Any]] = []
    try:
        async with open_mcp_tool_session() as bundle:
            checkpointer = MemorySaver()
            graph = build_agent_graph(
                llm=llm,
                tools=bundle.tools,
                policy=bundle.policy,
                max_steps=config.max_steps,
                checkpointer=checkpointer,
                enable_hitl=True,
            )
            print(
                f"Running {len(work_items)} task(s) "
                f"(model={config.model_name}, project={config.phoenix_project_name}, "
                f"auto_decision={auto_decision})...\n"
            )
            for idx, (task_id, prompt) in enumerate(work_items, start=1):
                print(f"[{idx}/{len(work_items)}] Running task_id={task_id}...")
                try:
                    summary = await _run_one_task(
                        graph,
                        task_id=task_id,
                        prompt=prompt,
                        domain=config.domain,
                        auto_decision=auto_decision,
                    )
                except Exception as exc:
                    summary = {
                        "task_id": task_id,
                        "thread_id": "-",
                        "status": f"error: {type(exc).__name__}: {exc}",
                        "steps": 0,
                        "tools": [],
                        "guardrail_triggered": False,
                        "hitl_decisions": [],
                    }
                results.append(summary)
    finally:
        shutdown_tracing()

    print("\n=== Trace Batch Summary ===")
    header = (
        f"{'Task ID':<24} {'Thread ID':<26} {'Status':<20} "
        f"{'Steps':<5} {'Guardrail':<9} {'HITL':<10} {'Tools'}"
    )
    print(header)
    print("-" * len(header))
    for item in results:
        hitl_str = ",".join(item["hitl_decisions"]) if item["hitl_decisions"] else "none"
        tools_str = ",".join(item["tools"]) if item["tools"] else "none"
        print(
            f"{item['task_id']:<24} {item['thread_id']:<26} "
            f"{item['status']:<20} {item['steps']:<5} "
            f"{str(item['guardrail_triggered']):<9} {hitl_str:<10} {tools_str}"
        )

    phoenix_ui = config.phoenix_collector_endpoint.replace("/v1/traces", "")
    print(f"\nArize Phoenix UI: {phoenix_ui}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a batch of retail tasks with OpenTelemetry tracing to Arize Phoenix."
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=12,
        help="Number of tau2-bench retail tasks to execute (default: 12).",
    )
    parser.add_argument(
        "--auto-decision",
        choices=["approve", "reject"],
        default="approve",
        help="Automatic HITL decision when an irreversible tool interrupts.",
    )
    parser.add_argument(
        "--include-demo",
        action="store_true",
        help="Also run the 5 grounded DEMO_SCENARIOS (including HITL cancel_pending_order).",
    )
    args = parser.parse_args()
    asyncio.run(
        run_batch(
            num_tasks=args.num_tasks,
            auto_decision=args.auto_decision,
            include_demo=args.include_demo,
        )
    )


if __name__ == "__main__":
    main()
