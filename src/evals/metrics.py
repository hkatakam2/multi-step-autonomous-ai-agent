"""Automated grading and 4-metric aggregation for tau2-bench Retail evals."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel, Field

from agent.tools import ensure_tau2_data_dir
from api.app import _content_to_text

_FAILURE_PREFIXES = (
    "Guardrail blocked (",
    "Human reviewer rejected",
)


class ExecutedToolCall(BaseModel):
    """Normalized record of one tool call attempted by the agent."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    succeeded: bool
    output: str = ""


class TrialResult(BaseModel):
    """Full grading record for a single `(task_id, trial_idx)` execution."""

    task_id: str
    trial_idx: int
    thread_id: str
    passed: bool
    db_match: bool
    communicate_match: bool
    expected_actions_count: int
    matched_actions_count: int
    tool_precision: float
    tool_recall: float
    tool_exact_match: bool
    expected_escalation: bool
    actual_escalation: bool
    escalation_outcome: Literal["valid", "false", "missed", "none"]
    turns: int
    steps: int
    guardrail_triggered: bool
    hitl_decisions: list[str] = Field(default_factory=list)
    executed_tools: list[ExecutedToolCall] = Field(default_factory=list)
    failure_category: str = "passed"
    error: str | None = None


class TaskAggregate(BaseModel):
    """Per-task summary across `n` trials."""

    task_id: str
    trials: int
    passes: int
    pass_rate: float
    passed_all_k: bool
    expected_escalation: bool
    escalation_outcomes: list[str] = Field(default_factory=list)
    failure_categories: list[str] = Field(default_factory=list)


class EvalSummary(BaseModel):
    """Aggregated evaluation report across all tasks and trials."""

    tag: str
    num_tasks: int
    k: int
    total_trials: int
    pass_at_k: dict[int, float]
    task_success_rate: float
    pass_k: float
    tool_exact_match_rate: float
    tool_precision: float
    tool_recall: float
    escalation_rate: float
    valid_escalation_rate: float
    false_escalation_rate: float
    missed_escalation_rate: float
    guardrail_trigger_rate: float
    per_task: list[TaskAggregate] = Field(default_factory=list)
    failure_categories: dict[str, int] = Field(default_factory=dict)


def _is_failed_tool_output(tool_name: str, output: str) -> bool:
    """Return True if a ToolMessage output represents a blocked, rejected, or errored call."""
    if output.startswith(_FAILURE_PREFIXES):
        return True
    if output.startswith(f"Tool error ({tool_name}):"):
        return True
    return False


def extract_executed_tool_calls(
    messages: Sequence[BaseMessage],
) -> list[ExecutedToolCall]:
    """Pair AIMessage tool_calls with their ToolMessage outcomes in execution order."""
    tool_outputs: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.tool_call_id:
            tool_outputs[str(msg.tool_call_id)] = _content_to_text(msg.content)

    executed: list[ExecutedToolCall] = []
    for msg in messages:
        if not isinstance(msg, AIMessage) or not msg.tool_calls:
            continue
        for call in msg.tool_calls:
            name = str(call.get("name", ""))
            call_id = str(call.get("id", ""))
            raw_args = call.get("args")
            args = dict(raw_args) if isinstance(raw_args, dict) else {}
            if call_id in tool_outputs:
                output = tool_outputs[call_id]
                succeeded = not _is_failed_tool_output(name, output)
            else:
                output = ""
                succeeded = False
            executed.append(
                ExecutedToolCall(
                    name=name,
                    args=args,
                    succeeded=succeeded,
                    output=output,
                )
            )
    return executed


def _init_environment_for_task(task: Any) -> Any:
    """Create a fresh tau2 Retail environment and apply any task initial_state."""
    ensure_tau2_data_dir()
    from tau2.domains.retail.environment import get_environment

    env = get_environment()
    initial_state = getattr(task, "initial_state", None)
    if initial_state is not None:
        init_data = getattr(initial_state, "initialization_data", None)
        init_actions = getattr(initial_state, "initialization_actions", None)
        if init_data is not None or init_actions is not None:
            env.set_state(
                initialization_data=init_data,
                initialization_actions=init_actions,
                message_history=[],
                strict=False,
            )
    return env


def evaluate_db_match(
    task: Any,
    executed_calls: Sequence[ExecutedToolCall],
) -> bool:
    """Replay expected vs. succeeded actual tool calls on fresh Retail DBs and compare hashes."""
    expected_env = _init_environment_for_task(task)
    actual_env = _init_environment_for_task(task)

    criteria = getattr(task, "evaluation_criteria", None)
    expected_actions = (getattr(criteria, "actions", None) or []) if criteria else []

    for action in expected_actions:
        name = getattr(action, "name", "")
        arguments = getattr(action, "arguments", None) or {}
        try:
            expected_env.use_tool(name, **arguments)
        except Exception:
            # Some tau2 gold action sequences include intentional negative lookups (e.g. missing product).
            continue

    for call in executed_calls:
        if not call.succeeded:
            continue
        try:
            actual_env.use_tool(call.name, **call.args)
        except Exception:
            continue

    return actual_env.get_db_hash() == expected_env.get_db_hash()


def _normalize_text(text: str) -> str:
    """Normalize text for case-insensitive, comma-tolerant substring checks."""
    return " ".join(text.lower().replace(",", "").split())


def evaluate_communicate_info(
    task: Any,
    messages: Sequence[BaseMessage],
) -> bool:
    """Return True if all required `communicate_info` facts appear in assistant text."""
    criteria = getattr(task, "evaluation_criteria", None)
    required_info = (
        getattr(criteria, "communicate_info", None) or [] if criteria else []
    )
    if not required_info:
        return True

    assistant_texts = [
        _normalize_text(_content_to_text(msg.content))
        for msg in messages
        if isinstance(msg, AIMessage) and _content_to_text(msg.content).strip()
    ]
    combined_text = "\n".join(assistant_texts)

    for info in required_info:
        needle = _normalize_text(str(info))
        if not needle:
            continue
        if needle not in combined_text:
            return False
    return True


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _action_matches_call(expected_action: Any, call: ExecutedToolCall) -> bool:
    """Check whether an ExecutedToolCall matches a tau2 expected Action."""
    compare_fn = getattr(expected_action, "compare_with_tool_call", None)
    if callable(compare_fn):
        try:
            from tau2.data_model.message import ToolCall

            tc = ToolCall(
                id="eval",
                name=call.name,
                arguments=call.args,
                requestor="assistant",
            )
            return bool(compare_fn(tc))
        except Exception:
            pass

    exp_name = getattr(expected_action, "name", None)
    if exp_name != call.name:
        return False
    exp_args = getattr(expected_action, "arguments", None) or {}
    compare_args = getattr(expected_action, "compare_args", None)
    if compare_args is not None:
        exp_cmp = {k: exp_args.get(k) for k in compare_args}
        act_cmp = {k: call.args.get(k) for k in compare_args}
        return _canonical_json(exp_cmp) == _canonical_json(act_cmp)
    return _canonical_json(exp_args) == _canonical_json(call.args)


def evaluate_tool_accuracy(
    task: Any,
    executed_calls: Sequence[ExecutedToolCall],
) -> tuple[int, int, float, float, bool]:
    """Compare succeeded tool calls against expected actions.

    Returns `(expected_count, matched_count, precision, recall, exact_match)`.
    """
    criteria = getattr(task, "evaluation_criteria", None)
    expected_actions = list(getattr(criteria, "actions", None) or []) if criteria else []
    succeeded_calls = [call for call in executed_calls if call.succeeded]

    expected_count = len(expected_actions)
    actual_count = len(succeeded_calls)

    if expected_count == 0:
        if actual_count == 0:
            return 0, 0, 1.0, 1.0, True
        return 0, 0, 0.0, 1.0, False

    unmatched_actual_indices = set(range(actual_count))
    matched_count = 0
    for expected_action in expected_actions:
        for idx in sorted(unmatched_actual_indices):
            if _action_matches_call(expected_action, succeeded_calls[idx]):
                matched_count += 1
                unmatched_actual_indices.remove(idx)
                break

    precision = matched_count / actual_count if actual_count > 0 else 0.0
    recall = matched_count / expected_count
    exact_match = matched_count == expected_count and actual_count == expected_count
    return expected_count, matched_count, precision, recall, exact_match


def classify_escalation(
    task: Any,
    executed_calls: Sequence[ExecutedToolCall],
) -> tuple[bool, bool, Literal["valid", "false", "missed", "none"]]:
    """Classify escalation expectation vs. actual `transfer_to_human_agents` call."""
    criteria = getattr(task, "evaluation_criteria", None)
    expected_actions = list(getattr(criteria, "actions", None) or []) if criteria else []
    expected_escalation = any(
        getattr(action, "name", None) == "transfer_to_human_agents"
        for action in expected_actions
    )
    actual_escalation = any(
        call.name == "transfer_to_human_agents" and call.succeeded
        for call in executed_calls
    )

    if expected_escalation and actual_escalation:
        return True, True, "valid"
    if not expected_escalation and actual_escalation:
        return False, True, "false"
    if expected_escalation and not actual_escalation:
        return True, False, "missed"
    return False, False, "none"


def grade_trial(
    *,
    task: Any,
    trial_idx: int,
    thread_id: str,
    messages: Sequence[BaseMessage],
    turns: int,
    steps: int,
    guardrail_events: Sequence[dict[str, Any]],
    hitl_decisions: Sequence[str],
    error: str | None = None,
) -> TrialResult:
    """Grade one completed multi-turn trial and return a full `TrialResult`."""
    task_id = str(getattr(task, "id", "unknown"))
    executed_tools = extract_executed_tool_calls(messages)

    db_match = evaluate_db_match(task, executed_tools) if error is None else False
    communicate_match = (
        evaluate_communicate_info(task, messages) if error is None else False
    )
    (
        expected_actions_count,
        matched_actions_count,
        tool_precision,
        tool_recall,
        tool_exact_match,
    ) = evaluate_tool_accuracy(task, executed_tools)
    expected_esc, actual_esc, esc_outcome = classify_escalation(task, executed_tools)

    escalation_ok = esc_outcome in {"valid", "none"}
    passed = error is None and db_match and communicate_match and escalation_ok

    if error is not None:
        failure_category = "runtime_error"
    elif passed:
        failure_category = "passed"
    elif esc_outcome == "false":
        failure_category = "false_escalation"
    elif esc_outcome == "missed":
        failure_category = "missed_escalation"
    elif not db_match:
        failure_category = "db_mismatch"
    else:
        failure_category = "communicate_mismatch"

    guardrail_triggered = any(
        event.get("type") == "guardrail_blocked" for event in guardrail_events
    )

    return TrialResult(
        task_id=task_id,
        trial_idx=trial_idx,
        thread_id=thread_id,
        passed=passed,
        db_match=db_match,
        communicate_match=communicate_match,
        expected_actions_count=expected_actions_count,
        matched_actions_count=matched_actions_count,
        tool_precision=round(tool_precision, 4),
        tool_recall=round(tool_recall, 4),
        tool_exact_match=tool_exact_match,
        expected_escalation=expected_esc,
        actual_escalation=actual_esc,
        escalation_outcome=esc_outcome,
        turns=turns,
        steps=steps,
        guardrail_triggered=guardrail_triggered,
        hitl_decisions=list(hitl_decisions),
        executed_tools=executed_tools,
        failure_category=failure_category,
        error=error,
    )


def _unbiased_pass_at_j(passes: int, total: int, j: int) -> float:
    """Exact tau2-bench unbiased pass^j estimator for one task: C(c, j) / C(n, j)."""
    if total < j or passes < j:
        return 0.0
    return math.comb(passes, j) / math.comb(total, j)


def aggregate_eval_results(
    *,
    tag: str,
    trials: Sequence[TrialResult],
    k: int,
) -> EvalSummary:
    """Compute pass^1..pass^k, tool accuracy, escalation rates, and per-task breakdowns."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    grouped: dict[str, list[TrialResult]] = {}
    for trial in trials:
        grouped.setdefault(trial.task_id, []).append(trial)

    per_task: list[TaskAggregate] = []
    for task_id, task_trials in grouped.items():
        passes = sum(1 for t in task_trials if t.passed)
        total = len(task_trials)
        per_task.append(
            TaskAggregate(
                task_id=task_id,
                trials=total,
                passes=passes,
                pass_rate=round(passes / total, 4) if total else 0.0,
                passed_all_k=(passes == total and total >= k),
                expected_escalation=any(t.expected_escalation for t in task_trials),
                escalation_outcomes=[t.escalation_outcome for t in task_trials],
                failure_categories=[t.failure_category for t in task_trials],
            )
        )

    num_tasks = len(per_task)
    pass_at_k: dict[int, float] = {}
    for j in range(1, k + 1):
        if num_tasks == 0:
            pass_at_k[j] = 0.0
        else:
            score = sum(
                _unbiased_pass_at_j(task.passes, task.trials, j) for task in per_task
            ) / num_tasks
            pass_at_k[j] = round(score, 4)

    total_trials = len(trials)
    if total_trials == 0:
        return EvalSummary(
            tag=tag,
            num_tasks=0,
            k=k,
            total_trials=0,
            pass_at_k=pass_at_k,
            task_success_rate=0.0,
            pass_k=0.0,
            tool_exact_match_rate=0.0,
            tool_precision=0.0,
            tool_recall=0.0,
            escalation_rate=0.0,
            valid_escalation_rate=0.0,
            false_escalation_rate=0.0,
            missed_escalation_rate=0.0,
            guardrail_trigger_rate=0.0,
            per_task=[],
            failure_categories={},
        )

    expected_esc_trials = [t for t in trials if t.expected_escalation]
    non_esc_trials = [t for t in trials if not t.expected_escalation]

    escalation_rate = sum(1 for t in trials if t.actual_escalation) / total_trials
    valid_escalation_rate = (
        sum(1 for t in expected_esc_trials if t.escalation_outcome == "valid")
        / len(expected_esc_trials)
        if expected_esc_trials
        else 0.0
    )
    missed_escalation_rate = (
        sum(1 for t in expected_esc_trials if t.escalation_outcome == "missed")
        / len(expected_esc_trials)
        if expected_esc_trials
        else 0.0
    )
    false_escalation_rate = (
        sum(1 for t in non_esc_trials if t.escalation_outcome == "false")
        / len(non_esc_trials)
        if non_esc_trials
        else 0.0
    )

    failure_counts = Counter(t.failure_category for t in trials)

    return EvalSummary(
        tag=tag,
        num_tasks=num_tasks,
        k=k,
        total_trials=total_trials,
        pass_at_k=pass_at_k,
        task_success_rate=pass_at_k.get(1, 0.0),
        pass_k=pass_at_k.get(k, 0.0),
        tool_exact_match_rate=round(
            sum(1 for t in trials if t.tool_exact_match) / total_trials, 4
        ),
        tool_precision=round(
            sum(t.tool_precision for t in trials) / total_trials, 4
        ),
        tool_recall=round(sum(t.tool_recall for t in trials) / total_trials, 4),
        escalation_rate=round(escalation_rate, 4),
        valid_escalation_rate=round(valid_escalation_rate, 4),
        false_escalation_rate=round(false_escalation_rate, 4),
        missed_escalation_rate=round(missed_escalation_rate, 4),
        guardrail_trigger_rate=round(
            sum(1 for t in trials if t.guardrail_triggered) / total_trials, 4
        ),
        per_task=per_task,
        failure_categories=dict(sorted(failure_counts.items())),
    )


def render_summary_markdown(summary: EvalSummary) -> str:
    """Format an `EvalSummary` as a readable Markdown report."""
    lines = [
        f"# Eval Summary: `{summary.tag}`",
        "",
        f"- **Tasks:** {summary.num_tasks} | **k:** {summary.k} | **Total Trials:** {summary.total_trials}",
        "",
        "## Core Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for j, score in sorted(summary.pass_at_k.items()):
        lines.append(f"| `pass^{j}` | {score * 100:.1f}% |")
    lines.extend(
        [
            f"| Tool Exact Match Rate | {summary.tool_exact_match_rate * 100:.1f}% |",
            f"| Tool Precision | {summary.tool_precision * 100:.1f}% |",
            f"| Tool Recall | {summary.tool_recall * 100:.1f}% |",
            f"| Escalation Rate (Overall) | {summary.escalation_rate * 100:.1f}% |",
            f"| Valid Escalation Rate | {summary.valid_escalation_rate * 100:.1f}% |",
            f"| False Escalation Rate | {summary.false_escalation_rate * 100:.1f}% |",
            f"| Missed Escalation Rate | {summary.missed_escalation_rate * 100:.1f}% |",
            f"| Guardrail Trigger Rate | {summary.guardrail_trigger_rate * 100:.1f}% |",
            "",
            "## Failure Categories",
            "",
            "| Category | Count |",
            "| --- | --- |",
        ]
    )
    for category, count in summary.failure_categories.items():
        lines.append(f"| `{category}` | {count} |")

    lines.extend(
        [
            "",
            "## Per-Task Breakdown",
            "",
            "| Task ID | Passes | Pass Rate | All `k` Passed | Expected Escalation | Outcomes |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for task in summary.per_task:
        lines.append(
            f"| `{task.task_id}` | {task.passes}/{task.trials} | "
            f"{task.pass_rate * 100:.1f}% | {'Yes' if task.passed_all_k else 'No'} | "
            f"{'Yes' if task.expected_escalation else 'No'} | "
            f"{', '.join(task.failure_categories)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _format_delta_pp(before: float, after: float) -> str:
    """Format a percentage-point delta with an explicit sign."""
    delta = (after - before) * 100.0
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.1f} pp"


def render_comparison_markdown(
    baseline: EvalSummary,
    improved: EvalSummary,
) -> str:
    """Render a Baseline vs. Improved Markdown comparison table and task-level diff."""
    k_key = min(baseline.k, improved.k)
    base_k = baseline.pass_at_k.get(k_key, baseline.pass_k)
    imp_k = improved.pass_at_k.get(k_key, improved.pass_k)

    rows = [
        ("`pass^1` (Task Success Rate)", baseline.task_success_rate, improved.task_success_rate),
        (f"`pass^{k_key}` (Consistency)", base_k, imp_k),
        ("Tool Exact Match Rate", baseline.tool_exact_match_rate, improved.tool_exact_match_rate),
        ("Tool Precision", baseline.tool_precision, improved.tool_precision),
        ("Tool Recall", baseline.tool_recall, improved.tool_recall),
        ("Escalation Rate (Overall)", baseline.escalation_rate, improved.escalation_rate),
        ("Valid Escalation Rate", baseline.valid_escalation_rate, improved.valid_escalation_rate),
        ("False Escalation Rate", baseline.false_escalation_rate, improved.false_escalation_rate),
        ("Missed Escalation Rate", baseline.missed_escalation_rate, improved.missed_escalation_rate),
        ("Guardrail Trigger Rate", baseline.guardrail_trigger_rate, improved.guardrail_trigger_rate),
    ]

    lines = [
        f"# Baseline (`{baseline.tag}`) vs. Improved (`{improved.tag}`)",
        "",
        f"- **Baseline:** {baseline.num_tasks} tasks, k={baseline.k} ({baseline.total_trials} trials)",
        f"- **Improved:** {improved.num_tasks} tasks, k={improved.k} ({improved.total_trials} trials)",
        "",
        "| Metric | Baseline | Improved | Delta |",
        "| --- | --- | --- | --- |",
    ]
    for label, before, after in rows:
        lines.append(
            f"| {label} | {before * 100:.1f}% | {after * 100:.1f}% | {_format_delta_pp(before, after)} |"
        )

    base_by_task = {t.task_id: t for t in baseline.per_task}
    imp_by_task = {t.task_id: t for t in improved.per_task}
    improved_tasks: list[str] = []
    regressed_tasks: list[str] = []

    for task_id, imp_task in imp_by_task.items():
        base_task = base_by_task.get(task_id)
        if base_task is None:
            continue
        if imp_task.pass_rate > base_task.pass_rate:
            improved_tasks.append(
                f"`{task_id}` ({base_task.passes}/{base_task.trials} -> {imp_task.passes}/{imp_task.trials})"
            )
        elif imp_task.pass_rate < base_task.pass_rate:
            regressed_tasks.append(
                f"`{task_id}` ({base_task.passes}/{base_task.trials} -> {imp_task.passes}/{imp_task.trials})"
            )

    lines.extend(["", "## Task-Level Changes", ""])
    lines.append(
        "- **Improved (`fail -> pass`):** "
        + (", ".join(improved_tasks) if improved_tasks else "None")
    )
    lines.append(
        "- **Regressed (`pass -> fail`):** "
        + (", ".join(regressed_tasks) if regressed_tasks else "None")
    )
    lines.append("")
    return "\n".join(lines)
