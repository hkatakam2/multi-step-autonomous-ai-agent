"""CLI entrypoint to run the tau2-bench Retail evaluation suite over MCP."""

from __future__ import annotations

import argparse
import asyncio

from agent.config import build_chat_model, load_config
from agent.observability import init_tracing, shutdown_tracing
from evals.dataset import load_eval_tasks
from evals.metrics import render_summary_markdown
from evals.runner import run_eval_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run tau2-bench Retail evaluation suite through the guarded MCP agent."
    )
    parser.add_argument(
        "--tag",
        default="baseline",
        help="Evaluation run tag (saved under <output-dir>/<tag>/ and tagged in Arize).",
    )
    parser.add_argument(
        "--tasks",
        type=int,
        default=15,
        help="Number of stratified Retail tasks to evaluate (default: 15).",
    )
    parser.add_argument(
        "--task-ids",
        default=None,
        help="Optional comma-separated list of explicit tau2 Retail task IDs.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of independent trials per task for pass^k (default: 3).",
    )
    parser.add_argument(
        "--max-user-turns",
        type=int,
        default=10,
        help="Maximum simulated customer turns per trial (default: 10).",
    )
    parser.add_argument(
        "--output-dir",
        default="eval_results",
        help="Directory to write results.json and summary.md (default: eval_results).",
    )
    parser.add_argument(
        "--no-tracing",
        action="store_true",
        help="Disable Arize Phoenix OpenTelemetry export for this run.",
    )
    return parser.parse_args()


async def _main() -> None:
    args = parse_args()
    config = load_config()
    if args.no_tracing:
        config.tracing_enabled = False

    init_tracing(config)
    try:
        task_id_list = (
            [tid.strip() for tid in args.task_ids.split(",") if tid.strip()]
            if args.task_ids
            else None
        )
        tasks = load_eval_tasks(task_ids=task_id_list, limit=args.tasks)
        agent_llm = build_chat_model(config)

        print(
            f"Starting eval tag='{args.tag}' | tasks={len(tasks)} | k={args.k} | "
            f"model={config.model_name} | tracing={config.tracing_enabled}"
        )
        summary, _, run_dir = await run_eval_suite(
            tasks=tasks,
            agent_llm=agent_llm,
            user_llm=agent_llm,
            k=args.k,
            tag=args.tag,
            max_steps=config.max_steps,
            max_user_turns=args.max_user_turns,
            domain=config.domain,
            output_dir=args.output_dir,
            verbose=True,
        )
        print()
        print(render_summary_markdown(summary))
        print(f"Saved evaluation artifacts to {run_dir}/")
    finally:
        shutdown_tracing()


if __name__ == "__main__":
    asyncio.run(_main())
