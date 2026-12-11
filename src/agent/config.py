"""Configuration and LLM client construction for the retail ReAct agent."""

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    """Runtime settings for the LangGraph ReAct agent."""

    gemini_api_key: str | None = None
    model_name: str = Field(default="gemini-2.5-flash")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_steps: int = Field(default=12, ge=1)
    checkpoint_db_path: str = Field(default=".checkpoints/agent.sqlite")
    checkpoint_db_url: str | None = None
    tracing_enabled: bool = Field(default=True)
    phoenix_collector_endpoint: str = Field(default="http://localhost:6006/v1/traces")
    phoenix_project_name: str = Field(default="tau2-retail-agent")
    domain: str = Field(default="retail")


def _parse_bool(value: str | None, default: bool = True) -> bool:
    """Parse an environment variable boolean string safely."""
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def load_config() -> AgentConfig:
    """Load agent configuration from environment variables and `.env`."""
    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    model_name = os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
    max_steps = int(os.getenv("AGENT_MAX_STEPS", "12"))
    temperature = float(os.getenv("AGENT_TEMPERATURE", "0.0"))
    checkpoint_db_path = os.getenv("CHECKPOINT_DB_PATH") or ".checkpoints/agent.sqlite"
    checkpoint_db_url = os.getenv("CHECKPOINT_DB_URL") or None
    tracing_enabled = _parse_bool(os.getenv("TRACING_ENABLED"), default=True)
    phoenix_collector_endpoint = (
        os.getenv("PHOENIX_COLLECTOR_ENDPOINT") or "http://localhost:6006/v1/traces"
    )
    phoenix_project_name = os.getenv("PHOENIX_PROJECT_NAME") or "tau2-retail-agent"
    domain = os.getenv("AGENT_DOMAIN") or "retail"
    return AgentConfig(
        gemini_api_key=api_key,
        model_name=model_name,
        temperature=temperature,
        max_steps=max_steps,
        checkpoint_db_path=checkpoint_db_path,
        checkpoint_db_url=checkpoint_db_url,
        tracing_enabled=tracing_enabled,
        phoenix_collector_endpoint=phoenix_collector_endpoint,
        phoenix_project_name=phoenix_project_name,
        domain=domain,
    )


def build_chat_model(config: AgentConfig) -> ChatGoogleGenerativeAI:
    """Instantiate the Gemini chat model from validated configuration."""
    if not config.gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
            "Add it to your .env file before running the live agent."
        )
    return ChatGoogleGenerativeAI(
        model=config.model_name,
        api_key=config.gemini_api_key,
        temperature=config.temperature,
    )
