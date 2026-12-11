"""Offline unit and MCP integration tests for the Slice 5 evaluation harness."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from evals.dataset import DEFAULT_RETAIL_EVAL_TASK_IDS, format_user_scenario, load_eval_tasks
from evals.metrics import (
    ExecutedToolCall,
    TrialResult,
    aggregate_eval_results,
    classify_escalation,
    evaluate_communicate_info,
    evaluate_db_match,
    evaluate_tool_accuracy,
    extract_executed_tool_calls,
    grade_trial,
    render_comparison_markdown,
)
from evals.runner import run_single_trial
from evals.user_simulator import STOP_TOKEN, UserSimulator


class _FakeLLM:
    """Minimal scripted chat model supporting bind_tools() and invoke()."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self._index = 0

    def bind_tools(self, tools: list[Any]) -> "_FakeLLM":
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        if self._index < len(self._responses):
            reply = self._responses[self._index]
            self._index += 1
        else:
            reply = self._responses[-1]
        return reply.model_copy(update={"id": None})


class _FakeUserSimulator:
    """Deterministic multi-turn customer simulator for offline MCP trial tests."""

    def __init__(self, initial: str, followups: list[tuple[str, bool]]) -> None:
        self._initial = initial
        self._followups = list(followups)
        self._idx = 0

    async def generate_initial_message(self) -> str:
        return self._initial

    async def respond(self, agent_message: str) -> tuple[str, bool]:
        if self._idx < len(self._followups):
            reply = self._followups[self._idx]
            self._idx += 1
            return reply
        return "", True


def test_load_eval_tasks_stratified_subset() -> None:
    tasks = load_eval_tasks()
    ids = [str(t.id) for t in tasks]
    assert len(tasks) == 15
    assert ids == list(DEFAULT_RETAIL_EVAL_TASK_IDS)
    assert {"10", "12", "50"}.issubset(set(ids))

    limited = load_eval_tasks(limit=3)
    assert [str(t.id) for t in limited] == list(DEFAULT_RETAIL_EVAL_TASK_IDS[:3])

    scenario_text = format_user_scenario(tasks[0])
    assert "Reason for call:" in scenario_text

    with pytest.raises(ValueError, match="Unknown tau2-bench retail task IDs"):
        load_eval_tasks(task_ids=["nonexistent_999"])


def test_user_simulator_strips_stop_token() -> None:
    sim_llm = _FakeLLM(
        responses=[
            AIMessage(content="Hi, I want to exchange my keyboard."),
            AIMessage(content=f"Yes, please go ahead! {STOP_TOKEN}"),
        ]
    )
    sim = UserSimulator(llm=sim_llm, task_scenario="Exchange keyboard", max_turns=5)

    async def _run() -> None:
        opening = await sim.generate_initial_message()
        assert opening == "Hi, I want to exchange my keyboard."
        reply, done = await sim.respond("Please confirm you want the exchange.")
        assert done is True
        assert reply == "Yes, please go ahead!"
        assert STOP_TOKEN not in reply

    asyncio.run(_run())


def test_extract_executed_tool_calls_distinguishes_failures() -> None:
    messages: list[BaseMessage] = [
        HumanMessage(content="Cancel order #W1"),
        AIMessage(
            content="",
            tool_calls=[
                {"id": "c1", "name": "get_order_details", "args": {"order_id": "#W1"}},
                {"id": "c2", "name": "cancel_pending_order", "args": {"order_id": "#W1"}},
                {"id": "c3", "name": "cancel_pending_order", "args": {"order_id": "#W1"}},
                {"id": "c4", "name": "get_product_details", "args": {"product_id": "bad"}},
            ],
        ),
        ToolMessage(tool_call_id="c1", name="get_order_details", content='{"status": "pending"}'),
        ToolMessage(
            tool_call_id="c2",
            name="cancel_pending_order",
            content="Guardrail blocked (missing_precondition): Call get_order_details first",
        ),
        ToolMessage(
            tool_call_id="c3",
            name="cancel_pending_order",
            content="Human reviewer rejected 'cancel_pending_order': wrong order.",
        ),
        ToolMessage(
            tool_call_id="c4",
            name="get_product_details",
            content="Tool error (get_product_details): Product not found",
        ),
    ]
    calls = extract_executed_tool_calls(messages)
    assert [c.name for c in calls] == [
        "get_order_details",
        "cancel_pending_order",
        "cancel_pending_order",
        "get_product_details",
    ]
    assert [c.succeeded for c in calls] == [True, False, False, False]


def test_evaluate_db_match_with_real_tau2_env() -> None:
    task0 = load_eval_tasks(task_ids=["0"])[0]
    gold_calls = [
        ExecutedToolCall(
            name=action.name,
            args=dict(action.arguments),
            succeeded=True,
        )
        for action in task0.evaluation_criteria.actions
    ]
    assert evaluate_db_match(task0, gold_calls) is True

    # Missing the final exchange write should fail DB comparison.
    assert evaluate_db_match(task0, gold_calls[:-1]) is False


def test_evaluate_communicate_info_and_tool_accuracy() -> None:
    task = SimpleNamespace(
        id="mock-comm",
        evaluation_criteria=SimpleNamespace(
            communicate_info=["8276.23", "polyester"],
            actions=[
                SimpleNamespace(
                    name="get_order_details",
                    arguments={"order_id": "#W1"},
                    compare_args=None,
                ),
                SimpleNamespace(
                    name="cancel_pending_order",
                    arguments={"order_id": "#W1", "reason": "no longer needed"},
                    compare_args=None,
                ),
            ],
        ),
    )

    msgs_ok = [AIMessage(content="Your refund is $8,276.23 and the shirt is polyester.")]
    msgs_missing = [AIMessage(content="Your refund is $8,276.23.")]
    assert evaluate_communicate_info(task, msgs_ok) is True
    assert evaluate_communicate_info(task, msgs_missing) is False

    executed = [
        ExecutedToolCall(name="get_order_details", args={"order_id": "#W1"}, succeeded=True),
        ExecutedToolCall(
            name="cancel_pending_order",
            args={"order_id": "#W1", "reason": "no longer needed"},
            succeeded=True,
        ),
    ]
    exp_cnt, matched_cnt, precision, recall, exact = evaluate_tool_accuracy(task, executed)
    assert (exp_cnt, matched_cnt, precision, recall, exact) == (2, 2, 1.0, 1.0, True)


@pytest.mark.parametrize(
    ("expected_name", "actual_name", "actual_ok", "expected_tuple"),
    [
        ("transfer_to_human_agents", "transfer_to_human_agents", True, (True, True, "valid")),
        ("get_order_details", "transfer_to_human_agents", True, (False, True, "false")),
        ("transfer_to_human_agents", "get_order_details", True, (True, False, "missed")),
        ("get_order_details", "get_order_details", True, (False, False, "none")),
        ("transfer_to_human_agents", "transfer_to_human_agents", False, (True, False, "missed")),
    ],
)
def test_classify_escalation_all_outcomes(
    expected_name: str,
    actual_name: str,
    actual_ok: bool,
    expected_tuple: tuple[bool, bool, str],
) -> None:
    task = SimpleNamespace(
        evaluation_criteria=SimpleNamespace(
            actions=[SimpleNamespace(name=expected_name, arguments={})]
        )
    )
    calls = [ExecutedToolCall(name=actual_name, args={}, succeeded=actual_ok)]
    assert classify_escalation(task, calls) == expected_tuple


def test_aggregate_eval_results_pass_at_k_and_comparison() -> None:
    # 2 tasks, k=3: task A passes 3/3, task B passes 2/3.
    # pass^1 = (1 + 2/3)/2 = 5/6 = 0.8333
    # pass^2 = (1 + 1/3)/2 = 2/3 = 0.6667
    # pass^3 = (1 + 0)/2 = 0.5
    def _trial(task_id: str, idx: int, passed: bool, esc_out: str = "none") -> TrialResult:
        return TrialResult(
            task_id=task_id,
            trial_idx=idx,
            thread_id=f"t-{task_id}-{idx}",
            passed=passed,
            db_match=passed,
            communicate_match=True,
            expected_actions_count=1,
            matched_actions_count=1 if passed else 0,
            tool_precision=1.0 if passed else 0.0,
            tool_recall=1.0 if passed else 0.0,
            tool_exact_match=passed,
            expected_escalation=False,
            actual_escalation=(esc_out == "false"),
            escalation_outcome=esc_out,  # type: ignore[arg-type]
            turns=2,
            steps=3,
            guardrail_triggered=False,
            failure_category="passed" if passed else "db_mismatch",
        )

    baseline_trials = [
        _trial("A", 0, True),
        _trial("A", 1, True),
        _trial("A", 2, True),
        _trial("B", 0, True),
        _trial("B", 1, True),
        _trial("B", 2, False),
    ]
    baseline = aggregate_eval_results(tag="baseline", trials=baseline_trials, k=3)
    assert baseline.pass_at_k[1] == pytest.approx(5 / 6, abs=1e-4)
    assert baseline.pass_at_k[2] == pytest.approx(2 / 3, abs=1e-4)
    assert baseline.pass_at_k[3] == pytest.approx(0.5, abs=1e-4)
    assert baseline.task_success_rate == baseline.pass_at_k[1]
    assert baseline.pass_k == baseline.pass_at_k[3]

    improved_trials = [
        _trial("A", 0, True),
        _trial("A", 1, True),
        _trial("A", 2, True),
        _trial("B", 0, True),
        _trial("B", 1, True),
        _trial("B", 2, True),
    ]
    improved = aggregate_eval_results(tag="improved", trials=improved_trials, k=3)
    report = render_comparison_markdown(baseline, improved)
    assert "Baseline (`baseline`) vs. Improved (`improved`)" in report
    assert "+50.0 pp" in report
    assert "`B` (2/3 -> 3/3)" in report


def test_run_single_trial_end_to_end_over_real_mcp() -> None:
    task0 = load_eval_tasks(task_ids=["0"])[0]
    gold_actions = task0.evaluation_criteria.actions

    agent_llm = _FakeLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_0",
                        "name": gold_actions[0].name,
                        "args": dict(gold_actions[0].arguments),
                    },
                    {
                        "id": "call_1",
                        "name": gold_actions[1].name,
                        "args": dict(gold_actions[1].arguments),
                    },
                    {
                        "id": "call_2",
                        "name": gold_actions[2].name,
                        "args": dict(gold_actions[2].arguments),
                    },
                    {
                        "id": "call_3",
                        "name": gold_actions[3].name,
                        "args": dict(gold_actions[3].arguments),
                    },
                ],
            ),
            AIMessage(
                content="I found the replacements. Please confirm you'd like me to process the exchange."
            ),
            AIMessage(
                content="Processing your exchange now.",
                tool_calls=[
                    {
                        "id": "call_4",
                        "name": gold_actions[4].name,
                        "args": dict(gold_actions[4].arguments),
                    }
                ],
            ),
            AIMessage(content="Your exchange for order #W2378156 has been completed!"),
        ]
    )
    simulator = _FakeUserSimulator(
        initial="Hi, I'm Yusuf Rossi (19122) and want to exchange items in #W2378156.",
        followups=[("Yes, please confirm the exchange.", False)],
    )

    async def _run() -> TrialResult:
        return await run_single_trial(
            task=task0,
            trial_idx=0,
            agent_llm=agent_llm,
            user_simulator=simulator,
            tag="offline-test",
            max_steps=8,
            max_user_turns=4,
        )

    result = asyncio.run(_run())
    assert result.passed is True
    assert result.db_match is True
    assert result.communicate_match is True
    assert result.tool_exact_match is True
    assert result.escalation_outcome == "none"
    assert result.hitl_decisions == ["approve"]
    assert result.turns == 2
    assert result.failure_category == "passed"
