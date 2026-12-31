import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://parivesh:change-me@localhost:5433/parivesh"
    api_key: str = ""
    portal_url: str = "https://parivesh.nic.in/newupgrade/"
    headless: bool = False
    captcha_timeout_seconds: int = 600
    navigation_timeout_seconds: int = 90
    request_delay_seconds: float = 3.0
    data_dir: Path = Path("data")
    tesseract_cmd: str = ""
    log_level: str = "INFO"

    # OpenAI configuration (all tasks use gpt-6-luna initially; never hardcoded in services)
    openai_api_key: str = ""
    openai_model_text: str = "gpt-6-luna"
    openai_model_vision: str = "gpt-6-luna"
    openai_model_review: str = "gpt-6-luna"

    # Pipeline mode & seal gate
    extraction_mode: Literal["llm", "rules", "hybrid"] = "llm"
    seal_required_for_valid: bool = True
    require_signature_with_seal: bool = False

    # Triage, concurrency & finite pilot cost controls
    max_vision_pages_per_doc: int = Field(default=15, ge=1)
    max_llm_cost_per_proposal_usd: float | None = 1.00
    stop_when_applicant_verified: bool = False
    stop_when_mobile_and_email_found: bool = True
    llm_concurrency: int = Field(default=3, ge=1)
    llm_max_output_tokens: int = Field(default=2048, ge=1)
    llm_max_retries: int = Field(default=3, ge=0)
    llm_request_timeout_seconds: float = Field(default=120.0, gt=0)

    # GPT-6 Luna pricing defaults (USD per 1M tokens; input_tokens includes image tokens)
    openai_input_cost_per_1m_usd: float = Field(default=0.10, ge=0.0)
    openai_output_cost_per_1m_usd: float = Field(default=0.50, ge=0.0)

    # Version stamps for safe two-layer SHA-256 cache reuse
    extraction_version: str = "v1"
    prompt_version: str = "v1"
    schema_version: str = "v1"

    @field_validator("extraction_mode", mode="before")
    @classmethod
    def _normalise_extraction_mode(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("max_llm_cost_per_proposal_usd", mode="before")
    @classmethod
    def _parse_optional_budget(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_llm_settings(self) -> "Settings":
        if not math.isfinite(self.openai_input_cost_per_1m_usd):
            raise ValueError("OPENAI_INPUT_COST_PER_1M_USD must be finite")
        if not math.isfinite(self.openai_output_cost_per_1m_usd):
            raise ValueError("OPENAI_OUTPUT_COST_PER_1M_USD must be finite")
        if not math.isfinite(self.llm_request_timeout_seconds):
            raise ValueError("LLM_REQUEST_TIMEOUT_SECONDS must be finite")
        if self.max_llm_cost_per_proposal_usd is not None:
            if (not math.isfinite(self.max_llm_cost_per_proposal_usd)
                    or self.max_llm_cost_per_proposal_usd <= 0):
                raise ValueError(
                    "MAX_LLM_COST_PER_PROPOSAL_USD must be a finite positive number"
                )
        if self.extraction_mode in {"llm", "hybrid"}:
            if self.max_llm_cost_per_proposal_usd is None:
                raise ValueError(
                    "MAX_LLM_COST_PER_PROPOSAL_USD must be set to a finite positive value "
                    "when EXTRACTION_MODE is 'llm' or 'hybrid'"
                )
            for env_name, model in (
                ("OPENAI_MODEL_TEXT", self.openai_model_text),
                ("OPENAI_MODEL_VISION", self.openai_model_vision),
                ("OPENAI_MODEL_REVIEW", self.openai_model_review),
            ):
                if not model or not model.strip():
                    raise ValueError(f"{env_name} must not be empty")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
