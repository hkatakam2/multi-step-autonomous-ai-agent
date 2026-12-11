# Demo Showcase & Walkthrough Guide

**Multi-Step Autonomous AI Agent (`tau2-bench` Retail)** — A bounded, guardrail-enforced ReAct agent built with **LangGraph**, **Model Context Protocol (MCP)**, **FastAPI**, **PostgreSQL / SQLite** checkpointing, and **OpenTelemetry / Arize Phoenix** observability.

---

## What This Project Demonstrates

Autonomous agents fail in production when they call tools blindly, get stuck in retry loops, mutate state without human oversight, or lack trace visibility. This system solves each of those failure modes in an end-to-end runnable stack:

1. **Bounded ReAct Execution (`src/agent/graph.py`)**: Explicit `agent → tool_gate → tools` LangGraph `StateGraph` capped at `AGENT_MAX_STEPS` (default `12`).
2. **Decoupled MCP Tool & Policy Boundary (`src/mcp_servers/retail_server.py`, `src/agent/mcp_client.py`)**: All 16 `tau2-bench` Retail tools and the domain policy (`tau2://retail/policy`) are served over stdio MCP and annotated with `risk_tier` (`read` vs. `irreversible`) and `required_preconditions`.
3. **Deterministic Pre-Execution Guardrails (`src/agent/guardrails.py`)**: Every tool call is checked in `tool_gate` before execution:
   - `unknown_tool` — blocks unregistered tool calls.
   - `schema_validation` — validates arguments against MCP JSON Schema (`jsonschema.Draft7Validator`) or Pydantic models.
   - `missing_precondition` — blocks irreversible mutations (e.g., `cancel_pending_order` before `get_order_details` succeeds).
   - `duplicate_tool_call` — circuit breaker after `max_identical_calls` (default `2`) identical `(tool_name, args)` signatures.
4. **Human-in-the-Loop (HITL) Sign-Off (`interrupt()` + Postgres Checkpointer)**: Any `irreversible` tool pauses the graph via LangGraph `interrupt()`, persists state to PostgreSQL (`AsyncPostgresSaver`, with SQLite fallback), and returns a `PendingApproval` payload until an operator submits `approve`, `reject`, or `edit` (`edited_args`) to `POST /runs/{thread_id}/decision`.
5. **End-to-End Observability (`src/agent/observability.py`)**: Emits OpenInference `AGENT`, `GUARDRAIL`, LangChain/LLM, and `mcp.call_tool.*` `TOOL` spans to Arize Phoenix correlated by `session.id = thread_id`.

---

## System Architecture & HITL Flow

### Component Architecture

```mermaid
flowchart LR
    Client["Client / Swagger UI (/docs)"] --> API["FastAPI Service (src/api/app.py)"]
    API --> Graph["LangGraph ReAct + Guardrails + HITL (src/agent/graph.py)"]
    Graph -->|Pause / Resume State| CP["Checkpointer Factory (src/agent/checkpointer.py)"]
    CP -->|CHECKPOINT_DB_URL set| PG["PostgreSQL (AsyncPostgresSaver)"]
    CP -->|Local fallback| SQ["SQLite (AsyncSqliteSaver)"]
    Graph -->|stdio MCP ClientSession| MCP["Retail MCP Server (src/mcp_servers/retail_server.py)"]
    MCP --> Tau2["tau2-bench Retail Environment & Policy"]
    API -.->|OTel / OpenInference Spans| Phoenix["Arize Phoenix (:6007 / :6006)"]
    Graph -.->|guardrail.check & mcp.call_tool.*| Phoenix
```

### Guarded HITL Sequence (Live Demo Walkthrough)

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI (/runs)
    participant Graph as LangGraph (agent -> tool_gate -> tools)
    participant DB as PostgreSQL Checkpointer
    participant MCP as Retail MCP Server
    actor Operator

    User->>API: POST /runs (Cancel order #W2974929)
    API->>Graph: ainvoke(thread_id)
    Graph->>MCP: find_user_id_by_name_zip / get_order_details
    MCP-->>Graph: Order #W2974929 (status: pending, $182.03)
    Graph->>Graph: tool_gate validates schema & preconditions
    Graph->>DB: interrupt() checkpoints PendingApproval
    API-->>User: 200 OK (status: "waiting_for_approval")
    Operator->>API: POST /runs/{thread_id}/decision (action: "approve")
    API->>Graph: ainvoke(Command(resume=decision))
    Graph->>DB: Load checkpointed thread state
    Graph->>MCP: cancel_pending_order(#W2974929)
    MCP-->>Graph: Order cancelled & refunded
    API-->>Operator: 200 OK (status: "completed")
```

---

## Visual Walkthrough (Screenshots)

### 1. API Health & PostgreSQL Checkpointer Verification
![Swagger UI Overview and Health Check](screenshots/01_swagger_api_overview.png)

- **What it shows:** FastAPI Swagger UI (`http://localhost:8000/docs`) executing `GET /health` with HTTP `200`, returning `{"status": "ok", "ready": true, "domain": "retail", "checkpoint_backend": "postgres"}`.
- **Demo talking point:** On startup, the FastAPI lifespan opens the external PostgreSQL checkpointer (`AsyncPostgresSaver`) and spawns the stdio MCP server subprocess before marking the service ready.

### 2. Guarded HITL Interrupt (`waiting_for_approval`)
![HITL Pause Waiting for Approval](screenshots/02_hitl_pause_waiting_approval.png)

- **What it shows:** `POST /runs` on thread `e59787a760b24da899b0ce168f3a9f60` after the agent verified Fatima Anderson (`find_user_id_by_name_zip`) and read order `#W2974929` (`get_order_details`). When the LLM proposes `cancel_pending_order`, `tool_gate` verifies that `get_order_details` has already succeeded, recognizes `risk_tier: "irreversible"`, and triggers `interrupt()`.
- **Demo talking point:** The API returns `status: "waiting_for_approval"` with the exact `PendingApproval` payload (`tool_name`, `args`, `risk_tier`, `rationale`) and `completed_tools` so an operator can review the mutation before any database write executes.

### 3. Operator Approval & Resumed Completion
![HITL Operator Approval Completed](screenshots/03_hitl_approve_completed.png)

- **What it shows:** `POST /runs/e59787a760b24da899b0ce168f3a9f60/decision` with `{"action": "approve", "reason": "Verified customer cancellation request"}`. LangGraph resumes from the PostgreSQL checkpoint, executes `cancel_pending_order` over MCP, and returns `status: "completed"` along with the `guardrail_events` audit entry and confirmation of the `$182.03` refund.
- **Demo talking point:** Operators can also submit `"action": "reject"` (returning a rejection `ToolMessage` to the agent) or `"action": "edit"` with `edited_args` (re-validated against the MCP schema before execution).

### 4. Arize Phoenix Project Traces Overview
![Arize Phoenix Traces List](screenshots/04_phoenix_traces_list.png)

- **What it shows:** The `tau2-retail-agent` project in Arize Phoenix displaying the recorded `agent.run` and `agent.resume` traces with end-to-end latency, status, and token counts.
- **Demo talking point:** Every HTTP run and resume emits correlated OpenTelemetry + OpenInference spans tied together by `session.id = thread_id`.

### 5. Trace Waterfall — Initial Run & HITL Pause (`agent.run`)
![Phoenix Trace Detail for agent.run](screenshots/05_phoenix_trace_detail_run.png)

- **What it shows:** Span hierarchy for `agent.run` (`agent.run` → LangGraph nodes → Gemini LLM calls → `mcp.call_tool.*`) alongside root span attributes (`session.id`, `agent.status: waiting_for_approval`, `agent.pending_tool: cancel_pending_order`, `agent.hitl_decision: pending_approval`).
- **Demo talking point:** Engineers can immediately see every MCP tool call, LLM prompt/response, and guardrail attribute leading up to the HITL pause.

### 6. Trace Waterfall — Resumed Approval & Execution (`agent.resume`)
![Phoenix Trace Detail for agent.resume](screenshots/06_phoenix_trace_detail_resume.png)

- **What it shows:** Span hierarchy for `agent.resume` (`agent.resume` → `mcp.call_tool.cancel_pending_order` → final Gemini response) with attributes `agent.hitl_decision: approve` and `agent.status: completed`.
- **Demo talking point:** The resume trace proves the approved mutation executed cleanly after human sign-off and links back to the same `session.id`.

---

## Reproducible Live Demo Commands (`curl`)

Start the stack (using non-conflicting Phoenix port `6007` if `6006` is already occupied, or default `6006`):

```bash
docker compose up -d --build
curl -s http://localhost:8000/health
```

Run the grounded `#W2974929` HITL demo end-to-end:

```bash
# 1. Start a thread (agent verifies identity + order #W2974929 and asks for confirmation)
RESP=$(curl -s -X POST "http://localhost:8000/runs" \
  -H "Content-Type: application/json" \
  -d '{"message": "Hi, I'\''m Fatima Anderson in zip code 32100 (I don'\''t recall my email). I ordered a skateboard in #W2974929 by mistake. Please verify my order status and, if it is pending, yes I explicitly confirm cancelling #W2974929 because it was ordered by mistake."}')
THREAD_ID=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["thread_id"])' <<< "$RESP")
echo "Thread: $THREAD_ID"

# 2. Confirm cancellation on the same thread -> pauses at status="waiting_for_approval"
curl -s -X POST "http://localhost:8000/runs" \
  -H "Content-Type: application/json" \
  -d "{\"thread_id\": \"$THREAD_ID\", \"message\": \"Yes, I confirm cancelling order #W2974929 because it was ordered by mistake.\"}"

# 3. Operator approves the pending irreversible tool call -> status="completed"
curl -s -X POST "http://localhost:8000/runs/$THREAD_ID/decision" \
  -H "Content-Type: application/json" \
  -d '{"action": "approve", "reason": "Verified customer cancellation request"}'

# 4. Inspect full persisted thread state
curl -s "http://localhost:8000/runs/$THREAD_ID"
```

---

## Verified Automated Test Coverage

Executed `uv run pytest -v` — **37 passed in 50.52s** across all 6 test suites:

| Test Suite | Tests Verified | What It Covers |
| :--- | :---: | :--- |
| `tests/test_graph_smoke.py` | 3 passed | `tau2-bench` Retail policy/tool loading, ReAct loop tool execution, `max_steps` termination bound |
| `tests/test_mcp_integration.py` | 4 passed | Stdio MCP tool/resource discovery, multi-step LangGraph execution over MCP, structured tool error handling, `tau2` decoupling |
| `tests/test_guardrails_hitl_api.py` | 7 passed | MCP `risk_tier` / precondition metadata, `missing_precondition`, `schema_validation`, `duplicate_tool_call` circuit breaker, FastAPI `approve` / `reject` / `edit` + `404` flows |
| `tests/test_tracing.py` | 5 passed | Tracing no-op mode, nested OpenInference spans, `GUARDRAIL` span emission, `session.id` correlation across HITL interrupt/resume, FastAPI metadata propagation |
| `tests/test_deployment_and_checkpointer.py` | 6 passed | `/health` readiness (`200` vs `503`), `resolve_checkpoint_backend`, SQLite fallback vs PostgreSQL checkpointer selection, config precedence |
| `tests/test_eval_harness.py` | 12 passed | Stratified task loading, user simulator stop-token handling, DB state matching, communication & tool precision/recall, escalation classification, `pass^k` aggregation, real MCP trial execution |

---

## Architecture Tradeoffs Quick Reference (Demo Q&A)

- **Why MCP over direct Python imports?** Decouples the LangGraph runtime (`src/agent/`) from `tau2-bench` (`src/mcp_servers/retail_server.py`). Swapping to Airline or another domain only swaps the MCP server.
- **Why Python `tool_gate` guardrails instead of prompt-only rules?** Prompts are probabilistic; enforcing preconditions, JSON Schema validation, and duplicate-call circuit breakers in code guarantees hard safety invariants across every trial.
- **Why LangGraph `interrupt()` + Postgres instead of Temporal?** Zero extra workflow infrastructure for interactive/sub-hour HITL approvals and horizontal API scaling; Temporal becomes worthwhile if approvals span days or require multi-service saga timers.
- **Why `pass^k` evaluation (`scripts/run_eval.py`) instead of `pass^1`?** `pass^1` masks flakiness; `pass^k` measures whether an agent succeeds across all `k` independent trials on a task.
