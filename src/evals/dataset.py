"""Stratified tau2-bench Retail evaluation task loader and scenario formatter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agent.tools import ensure_tau2_data_dir

# 15 stratified Retail tasks covering every action type + info-only + all 3 escalations:
# - Cancel pending order: 16, 31
# - Exchange delivered items: 0, 1
# - Return delivered items: 2, 5
# - Modify pending order items: 3, 4
# - Modify pending order address: 17
# - Modify pending order payment: 40
# - Modify user address: 22
# - Info-only (communicate_info, no DB mutation): 24
# - Escalation (transfer_to_human_agents): 10, 12, 50
DEFAULT_RETAIL_EVAL_TASK_IDS: tuple[str, ...] = (
    "16",
    "31",
    "0",
    "1",
    "2",
    "5",
    "3",
    "4",
    "17",
    "40",
    "22",
    "24",
    "10",
    "12",
    "50",
)


def load_eval_tasks(
    task_ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[Any]:
    """Load the stratified Retail task subset (or explicit IDs) in deterministic order."""
    ensure_tau2_data_dir()
    from tau2.domains.retail.environment import get_tasks

    all_tasks = {str(task.id): task for task in get_tasks()}
    selected_ids = list(task_ids) if task_ids is not None else list(DEFAULT_RETAIL_EVAL_TASK_IDS)
    if limit is not None:
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        selected_ids = selected_ids[:limit]

    missing = [tid for tid in selected_ids if str(tid) not in all_tasks]
    if missing:
        raise ValueError(f"Unknown tau2-bench retail task IDs: {missing}")

    return [all_tasks[str(tid)] for tid in selected_ids]


def format_user_scenario(task: Any) -> str:
    """Render a tau2 Task's user_scenario into clear customer-simulator instructions."""
    scenario = getattr(task, "user_scenario", None)
    if scenario is None:
        return "You are a retail customer asking for help with your order."

    parts: list[str] = []
    persona = getattr(scenario, "persona", None)
    if persona:
        parts.append(f"Persona: {persona}")

    instructions = getattr(scenario, "instructions", None)
    if isinstance(instructions, str):
        parts.append(instructions)
    elif instructions is not None:
        reason = getattr(instructions, "reason_for_call", None)
        known = getattr(instructions, "known_info", None)
        unknown = getattr(instructions, "unknown_info", None)
        extra = getattr(instructions, "task_instructions", None)
        if reason:
            parts.append(f"Reason for call: {reason}")
        if known:
            parts.append(f"Information you know: {known}")
        if unknown:
            parts.append(f"Information you do NOT know: {unknown}")
        if extra:
            parts.append(f"Additional instructions: {extra}")

    return "\n".join(parts) if parts else str(scenario)
