"""Lightweight LLM-driven customer simulator for multi-turn tau2-bench evals."""

from __future__ import annotations

import inspect
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from api.app import _content_to_text

STOP_TOKEN = "###STOP###"

_USER_SIM_SYSTEM_TEMPLATE = """You are roleplaying a retail customer interacting with a customer support agent.

Scenario details:
{scenario}

Rules:
1. Stay strictly in character as the customer described above.
2. Only share information listed under "Information you know" or "Reason for call", and only when relevant or asked.
3. Never invent details listed under "Information you do NOT know" — if asked, say you don't know or don't remember.
4. When the agent asks you to confirm an action (such as cancelling, returning, exchanging, or modifying an order) and it matches your goal, clearly confirm it.
5. Keep your replies concise and natural (1-3 sentences).
6. Output {stop_token} ONLY when your entire request is completely resolved, the agent confirms the requested action is done, or the agent tells you it is transferring/escalating you to a human agent.
"""


async def _invoke_llm(llm: Any, messages: list[BaseMessage]) -> BaseMessage:
    """Invoke a chat model asynchronously, falling back to sync invoke for fakes."""
    ainvoke = getattr(llm, "ainvoke", None)
    if callable(ainvoke) and inspect.iscoroutinefunction(ainvoke):
        return await ainvoke(messages)
    result = llm.invoke(messages)
    if inspect.isawaitable(result):
        return await result
    return result


class UserSimulator:
    """Simulated multi-turn customer powered by a LangChain chat model."""

    def __init__(
        self,
        llm: Any,
        task_scenario: str,
        max_turns: int = 10,
    ) -> None:
        self._llm = llm
        self._max_turns = max_turns
        self._turns_used = 0
        system_prompt = _USER_SIM_SYSTEM_TEMPLATE.format(
            scenario=task_scenario,
            stop_token=STOP_TOKEN,
        )
        self._history: list[BaseMessage] = [SystemMessage(content=system_prompt)]

    @property
    def turns_used(self) -> int:
        return self._turns_used

    async def generate_initial_message(self) -> str:
        """Generate the customer's opening request to start the conversation."""
        prompt = HumanMessage(
            content=(
                "Start the conversation with the support agent by stating your request "
                "clearly and naturally. Do not include the stop token yet."
            )
        )
        reply = await _invoke_llm(self._llm, [*self._history, prompt])
        text = _content_to_text(reply.content).replace(STOP_TOKEN, "").strip()
        if not text:
            text = "Hi, I need help with my order."
        self._history.append(AIMessage(content=text))
        self._turns_used += 1
        return text

    async def respond(self, agent_message: str) -> tuple[str, bool]:
        """Respond to an agent message and return `(reply_text, is_done)`."""
        if self._turns_used >= self._max_turns:
            return "", True

        # From the simulator LLM's perspective, the support agent is the interlocutor.
        self._history.append(HumanMessage(content=agent_message))
        reply = await _invoke_llm(self._llm, self._history)
        raw_text = _content_to_text(reply.content).strip()
        is_done = STOP_TOKEN in raw_text
        clean_text = raw_text.replace(STOP_TOKEN, "").strip()
        self._history.append(AIMessage(content=clean_text or STOP_TOKEN))
        self._turns_used += 1

        if not clean_text:
            return "", True
        return clean_text, is_done
