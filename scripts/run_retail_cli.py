"""CLI runner to execute and inspect the LangGraph ReAct agent over MCP."""

import argparse
import asyncio
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.config import build_chat_model, load_config
from agent.graph import build_agent_graph
from agent.mcp_client import open_mcp_tool_session
from agent.observability import annotate_run_span, init_tracing, shutdown_tracing, trace_agent_run
from agent.tools import load_retail_tasks

DEMO_SCENARIOS: list[dict[str, str]] = [
    {
        "id": "demo_1_order_lookup",
        "prompt": (
            "Hi, I'm Sofia Rossi (sofia.rossi2645@example.com). "
            "Can you check the status of my order #W5918442, list the items in it, "
            "and confirm the shipping address on file?"
        ),
    },
    {
        "id": "demo_2_cancel_pending",
        "prompt": (
            "Hi, I'm Fatima Anderson in zip code 32100 (I don't recall my email). "
            "I ordered a skateboard in #W2974929 by mistake. Please verify my order status "
            "and, if it is pending, yes I explicitly confirm cancelling #W2974929 "
            "because it was ordered by mistake."
        ),
    },
    {
        "id": "demo_3_product_variants",
        "prompt": (
            "I'm Mei Ahmed (mei.ahmed5231@example.com). What is the status of my order #W2631563, "
            "and what other available Smart Thermostat options do you carry?"
        ),
    },
    {
        "id": "demo_4_policy_check",
        "prompt": (
            "Hi, I'm Ava Moore in zip code 78234. Please look up my order #W4817420 "
            "and let me know if I can cancel it, or what my options are for the Water Bottle."
        ),
    },
    {
        "id": "demo_5_price_calculation",
        "prompt": (
            "Hi, I'm Omar Khan (omar.khan3563@example.com). Look up my order #W6304490 "
            "and calculate the exact combined price of the Skateboard and Air Purifier in it."
        ),
    },
]


def _truncate(text: str, max_len: int = 260) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3] + "..."


def _format_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


async def run_turn(graph: Any, messages: list[Any], verbose: bool = True) -> dict[str, Any]:
    """Stream one user turn through the ReAct graph and print step-by-step trace logs."""
    step = 0
    tools_called: list[str] = []
    completed_tools: list[str] = []
    guardrail_events: list[dict[str, Any]] = []
    final_answer = ""
    collected_messages = list(messages)

    async for update in graph.astream(
        {"messages": collected_messages, "step_count": 0},
        stream_mode="updates",
    ):
        for node_name, node_output in update.items():
            new_messages = node_output.get("messages", [])
            collected_messages.extend(new_messages)
            if "completed_tools" in node_output:
                completed_tools = list(node_output["completed_tools"])
            if "guardrail_events" in node_output:
                guardrail_events = list(node_output["guardrail_events"])

            if node_name == "agent":
                step = node_output.get("step_count", step + 1)
                for msg in new_messages:
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        call_desc = ", ".join(
                            f"{tc['name']}({tc['args']})" for tc in msg.tool_calls
                        )
                        tools_called.extend(tc["name"] for tc in msg.tool_calls)
                        if verbose:
                            print(f"  [Step {step}] Agent -> Tool Call: {call_desc}")
                    elif isinstance(msg, AIMessage):
                        final_answer = _format_content(msg.content)
                        if verbose:
                            print(f"  [Step {step}] Final Answer:\n    {final_answer}")

            elif node_name == "tools":
                for msg in new_messages:
                    if isinstance(msg, ToolMessage) and verbose:
                        content_str = _format_content(msg.content)
                        print(f"  [Tool Result] {msg.name}: {_truncate(content_str)}")

    return {
        "steps": step,
        "tools_called": tools_called,
        "completed_tools": completed_tools,
        "guardrail_events": guardrail_events,
        "final_answer": final_answer,
        "messages": collected_messages,
    }


async def run_demo_mode(num_tasks: int) -> None:
    config = load_config()
    llm = build_chat_model(config)
    scenarios = DEMO_SCENARIOS[:num_tasks]
    init_tracing(config, batch=False)

    print(f"Running {len(scenarios)} demo scenario(s) with model={config.model_name}\n")
    try:
        for idx, scenario in enumerate(scenarios, start=1):
            async with open_mcp_tool_session() as bundle:
                print(f"Connected to MCP server: discovered {len(bundle.tools)} tool(s)")
                graph = build_agent_graph(
                    llm=llm,
                    tools=bundle.tools,
                    policy=bundle.policy,
                    max_steps=config.max_steps,
                    enable_hitl=False,
                )
                print(f"=== [{idx}/{len(scenarios)}] {scenario['id']} ===")
                print(f"User: {scenario['prompt']}")
                thread_id = f"cli-demo-{scenario['id']}-{uuid4().hex[:6]}"
                with trace_agent_run(
                    thread_id=thread_id,
                    task_id=scenario["id"],
                    domain=config.domain,
                    operation="run",
                ) as span:
                    summary = await run_turn(
                        graph, [HumanMessage(content=scenario["prompt"])]
                    )
                    annotate_run_span(
                        span,
                        status="completed",
                        step_count=summary["steps"],
                        completed_tools=summary["completed_tools"],
                        guardrail_events=summary["guardrail_events"],
                    )
                print(
                    f"Summary: {summary['steps']} step(s), "
                    f"tools={summary['tools_called'] or ['none']}\n"
                )
    finally:
        shutdown_tracing()


async def run_tasks_mode(num_tasks: int) -> None:
    config = load_config()
    llm = build_chat_model(config)
    tasks = load_retail_tasks(limit=num_tasks)
    init_tracing(config, batch=False)

    print(f"Running {len(tasks)} tau2-bench retail task(s) with model={config.model_name}\n")
    try:
        for idx, task in enumerate(tasks, start=1):
            async with open_mcp_tool_session() as bundle:
                print(f"Connected to MCP server: discovered {len(bundle.tools)} tool(s)")
                graph = build_agent_graph(
                    llm=llm,
                    tools=bundle.tools,
                    policy=bundle.policy,
                    max_steps=config.max_steps,
                    enable_hitl=False,
                )
                instructions = task.user_scenario.instructions
                prompt = (
                    f"{instructions.known_info}\n"
                    f"Request: {instructions.reason_for_call}"
                ).strip()
                print(f"=== [{idx}/{len(tasks)}] Task {task.id} ===")
                print(f"User: {prompt}")
                thread_id = f"cli-task-{task.id}-{uuid4().hex[:6]}"
                with trace_agent_run(
                    thread_id=thread_id,
                    task_id=str(task.id),
                    domain=config.domain,
                    operation="run",
                ) as span:
                    summary = await run_turn(graph, [HumanMessage(content=prompt)])
                    annotate_run_span(
                        span,
                        status="completed",
                        step_count=summary["steps"],
                        completed_tools=summary["completed_tools"],
                        guardrail_events=summary["guardrail_events"],
                    )
                print(
                    f"Summary: {summary['steps']} step(s), "
                    f"tools={summary['tools_called'] or ['none']}\n"
                )
    finally:
        shutdown_tracing()


async def run_interactive_mode() -> None:
    config = load_config()
    llm = build_chat_model(config)
    init_tracing(config, batch=False)
    session_thread_id = f"cli-interactive-{uuid4().hex[:8]}"

    try:
        async with open_mcp_tool_session() as bundle:
            print(f"Connected to MCP server: discovered {len(bundle.tools)} tool(s)")
            graph = build_agent_graph(
                llm=llm,
                tools=bundle.tools,
                policy=bundle.policy,
                max_steps=config.max_steps,
                enable_hitl=False,
            )

            print(
                f"Interactive Retail Agent (model={config.model_name}). "
                "Type 'exit' or 'quit' to stop.\n"
            )
            history: list[Any] = []
            while True:
                try:
                    user_input = (await asyncio.to_thread(input, "You: ")).strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting.")
                    break
                if not user_input or user_input.lower() in {"exit", "quit"}:
                    print("Goodbye.")
                    break
                history.append(HumanMessage(content=user_input))
                with trace_agent_run(
                    thread_id=session_thread_id,
                    domain=config.domain,
                    operation="run",
                ) as span:
                    result = await run_turn(graph, history)
                    annotate_run_span(
                        span,
                        status="completed",
                        step_count=result["steps"],
                        completed_tools=result["completed_tools"],
                        guardrail_events=result["guardrail_events"],
                    )
                history = result["messages"]
                print()
    finally:
        shutdown_tracing()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the LangGraph ReAct agent on tau2-bench Retail via MCP."
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "tasks", "interactive"],
        default="demo",
        help="Execution mode: demo (grounded single-turn scenarios), tasks (tau2 tasks), or interactive chat.",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=5,
        help="Number of tasks/scenarios to run in demo or tasks mode.",
    )
    args = parser.parse_args()

    if args.mode == "demo":
        asyncio.run(run_demo_mode(args.num_tasks))
    elif args.mode == "tasks":
        asyncio.run(run_tasks_mode(args.num_tasks))
    else:
        asyncio.run(run_interactive_mode())


if __name__ == "__main__":
    main()
