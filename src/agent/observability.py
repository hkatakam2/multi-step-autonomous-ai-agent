"""OpenTelemetry + OpenInference observability for local Arize Phoenix."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from openinference.instrumentation import using_attributes
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter
from phoenix.otel import register

from agent.config import AgentConfig

_ACTIVE_PROVIDER: TracerProvider | None = None
_LANGCHAIN_INSTRUMENTOR: LangChainInstrumentor | None = None


def get_tracer(name: str = "tau2.agent") -> trace.Tracer:
    """Return a tracer bound to the active provider, or a no-op/default tracer."""
    if _ACTIVE_PROVIDER is not None:
        return _ACTIVE_PROVIDER.get_tracer(name)
    return trace.get_tracer(name)


def init_tracing(
    config: AgentConfig | None = None,
    *,
    span_exporter: SpanExporter | None = None,
    batch: bool = True,
    force_reconfigure: bool = False,
) -> TracerProvider | None:
    """Initialize OpenTelemetry tracing and LangChain/LangGraph instrumentation."""
    global _ACTIVE_PROVIDER, _LANGCHAIN_INSTRUMENTOR

    if config is not None and not config.tracing_enabled and span_exporter is None:
        return None

    if _ACTIVE_PROVIDER is not None and not force_reconfigure:
        return _ACTIVE_PROVIDER

    if force_reconfigure:
        if _LANGCHAIN_INSTRUMENTOR is not None and getattr(
            _LANGCHAIN_INSTRUMENTOR, "is_instrumented_by_opentelemetry", False
        ):
            _LANGCHAIN_INSTRUMENTOR.uninstrument()
        if _ACTIVE_PROVIDER is not None:
            _ACTIVE_PROVIDER.shutdown()
            _ACTIVE_PROVIDER = None

    project_name = config.phoenix_project_name if config else "tau2-retail-agent"
    endpoint = (
        config.phoenix_collector_endpoint
        if config
        else "http://localhost:6006/v1/traces"
    )

    if span_exporter is not None:
        provider: TracerProvider = TracerProvider(
            resource=Resource.create({"openinference.project.name": project_name})
        )
        provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    else:
        provider = register(
            project_name=project_name,
            endpoint=endpoint,
            batch=batch,
            auto_instrument=False,
            set_global_tracer_provider=True,
            verbose=False,
        )

    instrumentor = _LANGCHAIN_INSTRUMENTOR or LangChainInstrumentor()
    if not getattr(instrumentor, "is_instrumented_by_opentelemetry", False):
        instrumentor.instrument(tracer_provider=provider)
    _LANGCHAIN_INSTRUMENTOR = instrumentor
    _ACTIVE_PROVIDER = provider
    return provider


def flush_tracing(timeout_millis: int = 5000) -> None:
    """Force-flush buffered spans from the active TracerProvider."""
    if _ACTIVE_PROVIDER is not None:
        _ACTIVE_PROVIDER.force_flush(timeout_millis=timeout_millis)


def shutdown_tracing() -> None:
    """Flush, uninstrument LangChain, and shut down the active TracerProvider."""
    global _ACTIVE_PROVIDER, _LANGCHAIN_INSTRUMENTOR

    if _ACTIVE_PROVIDER is not None:
        _ACTIVE_PROVIDER.force_flush(timeout_millis=5000)

    if _LANGCHAIN_INSTRUMENTOR is not None and getattr(
        _LANGCHAIN_INSTRUMENTOR, "is_instrumented_by_opentelemetry", False
    ):
        _LANGCHAIN_INSTRUMENTOR.uninstrument()

    if _ACTIVE_PROVIDER is not None:
        _ACTIVE_PROVIDER.shutdown()
        _ACTIVE_PROVIDER = None


@contextmanager
def trace_agent_run(
    *,
    thread_id: str,
    task_id: str | None = None,
    domain: str = "retail",
    operation: str = "run",
    hitl_decision: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Iterator[trace.Span]:
    """Create a root AGENT span and attach OpenInference session + metadata context."""
    metadata: dict[str, Any] = {
        "thread_id": thread_id,
        "domain": domain,
        "operation": operation,
    }
    if task_id is not None:
        metadata["task_id"] = task_id
    if hitl_decision is not None:
        metadata["hitl_decision"] = hitl_decision
    if extra_metadata:
        metadata.update(extra_metadata)

    tracer = get_tracer("tau2.agent")
    with using_attributes(
        session_id=thread_id,
        metadata=metadata,
        tags=[domain, operation],
    ):
        with tracer.start_as_current_span(f"agent.{operation}") as span:
            span.set_attribute("openinference.span.kind", "AGENT")
            span.set_attribute("session.id", thread_id)
            span.set_attribute("agent.thread_id", thread_id)
            span.set_attribute("agent.domain", domain)
            span.set_attribute("agent.operation", operation)
            span.set_attribute("agent.guardrail_triggered", False)
            if task_id is not None:
                span.set_attribute("agent.task_id", task_id)
            if hitl_decision is not None:
                span.set_attribute("agent.hitl_decision", hitl_decision)
            yield span


def annotate_run_span(
    span: trace.Span,
    *,
    status: str,
    step_count: int,
    completed_tools: Sequence[str],
    guardrail_events: Sequence[dict[str, Any]],
    hitl_decision: str | None = None,
    pending_tool: str | None = None,
) -> None:
    """Attach final run status, guardrail triggers, and HITL outcome to a root span."""
    guardrail_rules = [
        str(event["rule"])
        for event in guardrail_events
        if event.get("type") == "guardrail_blocked" and event.get("rule")
    ]
    hitl_actions = [
        str(event["action"])
        for event in guardrail_events
        if event.get("type") == "hitl_decision" and event.get("action")
    ]

    if hitl_decision is not None:
        resolved_hitl = hitl_decision
    elif hitl_actions:
        resolved_hitl = hitl_actions[-1]
    elif pending_tool is not None:
        resolved_hitl = "pending_approval"
    else:
        resolved_hitl = "none"

    span.set_attribute("agent.status", status)
    span.set_attribute("agent.step_count", int(step_count))
    span.set_attribute("agent.completed_tools", ",".join(completed_tools))
    span.set_attribute("agent.guardrail_triggered", bool(guardrail_rules))
    span.set_attribute("agent.guardrail_rules", ",".join(guardrail_rules))
    span.set_attribute("agent.hitl_decision", resolved_hitl)
    if pending_tool is not None:
        span.set_attribute("agent.pending_tool", pending_tool)
