# Multi-Step Autonomous AI Agent (`tau2-bench` Retail)

A production-style, bounded ReAct agent built with **LangGraph**, **Model Context Protocol (MCP)**, **FastAPI**, **OpenTelemetry / Arize Phoenix**, and **PostgreSQL / SQLite** persistence — designed to demonstrate how to ship reliable, observable, human-governed autonomous agents.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / Swagger UI (/docs)"] --> API["FastAPI Service (src/api/app.py)"]
    API --> Graph["LangGraph ReAct + Guardrails + HITL (src/agent/graph.py)"]
    Graph -->|Pause / Resume State| CP["Checkpointer Factory (src/agent/checkpointer.py)"]
    CP -->|CHECKPOINT_DB_URL set| PG["PostgreSQL (AsyncPostgresSaver)"]
    CP -->|Local fallback| SQ["SQLite (AsyncSqliteSaver)"]
    Graph -->|stdio MCP ClientSession| MCP["Retail MCP Server (src/mcp_servers/retail_server.py)"]
    MCP --> Tau2["tau2-bench Retail Environment & Policy"]
    API -.->|OTel / OpenInference Spans| Phoenix["Arize Phoenix (:6006)"]
    Graph -.->|mcp.call_tool.* & LangChain spans| Phoenix
```

### Core Capabilities
1. **Bounded ReAct Loop (`src/agent/graph.py`)**: Explicit `agent → tool_gate → tools` state machine capped by `max_steps` (`AGENT_MAX_STEPS`, default `12`).
2. **Decoupled MCP Tool & Policy Layer (`src/mcp_servers/retail_server.py`, `src/agent/mcp_client.py`)**: Tools and the domain policy (`tau2://retail/policy`) are served over stdio MCP and annotated with `risk_tier` (`read` vs. `irreversible`) and `required_preconditions`.
3. **Deterministic Pre-Execution Guardrails (`src/agent/guardrails.py`)**: Every tool call passes through `tool_gate` before execution:
   - `unknown_tool`: rejects unregistered tool names.
   - `schema_validation`: validates arguments against the MCP JSON Schema / Pydantic model.
   - `missing_precondition`: blocks irreversible mutations (e.g., `cancel_pending_order` before `get_order_details` has succeeded).
   - `duplicate_tool_call`: trips a circuit breaker after `max_identical_calls` (default `2`) identical `(tool_name, args)` calls.
4. **Human-in-the-Loop (HITL) Sign-Off (`interrupt()` + FastAPI)**: Any `irreversible` tool triggers LangGraph `interrupt()` with a `PendingApproval` payload and checkpoints the thread. Operators resume via `POST /runs/{thread_id}/decision` with `approve`, `reject`, or `edit` (`edited_args`).
5. **Observability (`src/agent/observability.py`)**: Emits OpenInference `AGENT`, LangChain/LLM, and `mcp.call_tool.*` `TOOL` spans correlated by `session.id = thread_id`, plus `agent.status`, `agent.guardrail_triggered`, `agent.guardrail_rules`, and `agent.hitl_decision`.

---

## Key Design Decisions & Tradeoffs

| Decision | Choice Made | Tradeoff & When to Change |
| :--- | :--- | :--- |
| **Tool boundary via MCP** | Stdio MCP server (`retail_server.py`) | Adds subprocess startup latency on lifespan init, but cleanly decouples the LangGraph runtime from `tau2-bench`. Swapping to another domain (e.g., Airline) only swaps the MCP server. |
| **HITL via LangGraph `interrupt()` vs. Temporal** | Native LangGraph checkpointer + `interrupt()` | Zero extra workflow infrastructure for sub-hour approvals and live API demos. Introduce **Temporal** when approvals wait days across deployments, require scheduled SLA timeouts/reminders, or coordinate multi-service sagas. |
| **Checkpointer persistence (`Postgres` + `SQLite` fallback)** | `CHECKPOINT_DB_URL` → `AsyncPostgresSaver`; fallback → `AsyncSqliteSaver` | Local dev works zero-config with `.checkpoints/agent.sqlite`. Container platforms like AWS App Runner are stateless and scale horizontally, so production sets `CHECKPOINT_DB_URL` to external Postgres. |
| **Code guardrails vs. prompt-only rules** | Deterministic `tool_gate` checks in Python | Prompts drift across trials; enforcing preconditions, schema checks, and duplicate-call circuit breakers in graph code guarantees hard safety invariants regardless of LLM variance. |
| **Reliability metric: `pass^k` vs. `pass^1`** | Multi-trial `k` evaluation via `scripts/run_eval.py` | Single-run `pass^1` hides flakiness. `pass^k` (succeeding on all `k` independent trials) exposes non-deterministic tool/policy failures that break production trust. |

---

## Evaluation Harness (`tau2-bench` Retail)

The eval suite (`src/evals/`) runs stratified `tau2-bench` Retail tasks end-to-end through the real MCP server and grades database state, tool calls, and escalation behavior across `k` trials per task.

```bash
# 1. Run baseline evaluation (example: 15 tasks x 3 trials)
uv run python scripts/run_eval.py --tag baseline --tasks 15 --k 3

# 2. Run improved evaluation after prompt / guardrail / tool-contract edits
uv run python scripts/run_eval.py --tag improved --tasks 15 --k 3

# 3. Generate comparison report
uv run python scripts/compare_evals.py \
  --baseline eval_results/baseline/results.json \
  --improved eval_results/improved/results.json \
  --output eval_results/comparison.md
```

### Before / After Eval Template

Measured on 15 stratified `tau2-bench` Retail tasks × `k=3` = 45 trials per run via `scripts/compare_evals.py`, comparing the raw policy baseline (`--tag baseline`) against the operational tool-economy & escalation-discipline prompt update in [`src/agent/graph.py`](src/agent/graph.py) (`--tag improved`):

| Metric | Baseline (`--tag baseline`) | Improved (`--tag improved`) | Delta | Why It Matters |
| :--- | :---: | :---: | :---: | :--- |
| `task_success_rate` (`pass^1`) | `97.8%` | `100.0%` | `+2.2 pp` | Average end-state DB + communication accuracy per trial |
| `pass^k` (`k=3`) | `93.3%` | `100.0%` | `+6.7 pp` | Reliability across all `k` independent trials of each task |
| `tool_exact_match_rate` | `17.8%` | `22.2%` | `+4.4 pp` | Exact sequence & argument alignment with expected mutations |
| `tool_precision` / `tool_recall` | `75.6% / 90.9%` | `78.7% / 91.1%` | `+3.1 pp / +0.2 pp` | Avoids unnecessary or missed state-changing tool calls |
| `valid_escalation_rate` | `100.0%` | `100.0%` | `+0.0 pp` | Escalates to human when policy requires, without false alarms |
| `guardrail_trigger_rate` | `0.0%` | `0.0%` | `+0.0 pp` | Frequency of deterministic pre-execution interventions |

---

## Trace Debugging Playbook (Arize Phoenix)

When inspecting failed trials in Arize Phoenix (`http://localhost:6006`), filter by `agent.guardrail_triggered = true` or `session.id = <thread_id>` to diagnose these three failure classes:

1. **Premature irreversible mutation (`missing_precondition`)**
   - *Trace symptom:* `agent.guardrail_rules` includes `missing_precondition` on `cancel_pending_order` or `modify_pending_order_*`. The LLM attempted to mutate an order directly from user-supplied IDs without reading the order state first.
   - *Fix:* The guardrail returns an actionable `ToolMessage` naming the required lookup (`get_order_details` or `get_user_details`), allowing the agent to self-correct on the next ReAct turn instead of mutating unverified state.
2. **Schema / argument hallucinations (`schema_validation` & `Tool error (...)`)**
   - *Trace symptom:* `mcp.call_tool.*` span shows `mcp.is_error = true` or `agent.guardrail_rules` records `schema_validation` (e.g., malformed payment method ID or missing item list).
   - *Fix:* Pre-execution `jsonschema` validation catches malformed payloads before invoking MCP, and structured error text lets the LLM repair arguments without crashing the session.
3. **Stalled tool-call retry loop (`duplicate_tool_call`)**
   - *Trace symptom:* Multiple consecutive `AIMessage` tool calls with identical `(name, args)` signatures consuming `step_count` until `max_steps` is exhausted.
   - *Fix:* `canonical_call_signature` + `duplicate_tool_call` trips after 2 identical calls and steers the LLM to choose a different lookup, ask the user, or escalate via `transfer_to_human_agents`.

---

## Local Quickstart (Docker Compose)

Docker Compose starts **PostgreSQL** (`:5432`), **Arize Phoenix** (`:6006`), and the **FastAPI Agent API** (`:8000`) wired together with externalized Postgres checkpointing.

```bash
# 1. Ensure GEMINI_API_KEY is set in .env (or export it in your shell)
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...

# 2. Build and start the full stack
docker compose up -d --build

# 3. Verify readiness & Postgres checkpointer backend
curl -s http://localhost:8000/health
```

- **Swagger UI:** http://localhost:8000/docs
- **Arize Phoenix Traces:** http://localhost:6006

### 3-Command HITL Demo (`curl`)

1. **Start a run** (the agent inspects the order, then pauses at `waiting_for_approval` before `cancel_pending_order`):
   ```bash
   curl -s -X POST "http://localhost:8000/runs" \
     -H "Content-Type: application/json" \
     -d '{"message": "Please cancel my pending order #W2611340 for user noah_patel_6978@example.com because I ordered by mistake."}'
   ```
2. **Approve the pending action** (substitute `<THREAD_ID>` from step 1):
   ```bash
   curl -s -X POST "http://localhost:8000/runs/<THREAD_ID>/decision" \
     -H "Content-Type: application/json" \
     -d '{"action": "approve", "reason": "Verified customer cancellation request"}'
   ```
3. **Inspect final run state** (verify `status: "completed"` and `completed_tools`):
   ```bash
   curl -s "http://localhost:8000/runs/<THREAD_ID>"
   ```

---

## AWS Deployment (ECS Fargate / App Runner)

[`scripts/deploy_ecs.sh`](scripts/deploy_ecs.sh) builds a `linux/amd64` container image, pushes it to Amazon ECR, provisions the ECS cluster, CloudWatch log group, security group (TCP `8000`), and Fargate service, and prints the live public URL.

```bash
export GEMINI_API_KEY="your-gemini-api-key"
# Recommended for stateless production persistence across task restarts/scaling:
export CHECKPOINT_DB_URL="postgresql://user:password@your-rds-or-neon-host:5432/agent_checkpoints"

./scripts/deploy_ecs.sh
# Or reuse an image already pushed to ECR:
# SKIP_BUILD=true ./scripts/deploy_ecs.sh
```

> **Note:** If `CHECKPOINT_DB_URL` is omitted, the container falls back to local SQLite inside the container filesystem, which is ephemeral across ECS task restarts or multi-instance scaling.

For AWS accounts with App Runner enabled, [`scripts/deploy_apprunner.sh`](scripts/deploy_apprunner.sh) deploys the same ECR image to AWS App Runner with HTTPS and `/health` checks.

---

## Running Tests Locally

```bash
uv sync --group dev
uv run pytest -v
```
