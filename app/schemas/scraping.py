from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field


class SearchFilters(BaseModel):
    """Values are the option texts shown on the portal. None means 'leave as Select'."""
    clearance_type: str = "Environmental Clearance"
    issuing_authority: str | None = "SEIAA"
    state: str | None = "TAMIL NADU"
    sector: str | None = "INFRA-2"
    year: str | None = "2026"
    proposal_status: str | None = "ACCEPTED"
    proposal_type: str | None = None
    activity: str | None = None  # "Schedule No.", e.g. "8(a) Building / Construction"
    start_date: date | None = None
    end_date: date | None = None
    text: str | None = None  # proposal number, name, proponent or area


class StartScrapingRequest(BaseModel):
    filters: SearchFilters = Field(default_factory=SearchFilters)
    max_proposals: int | None = Field(
        None,
        ge=0,
        description="Number of proposals to process; omit, null, or 0 means all results",
    )
    auto_continue: bool = Field(True, description="False: wait for POST /continue after CAPTCHA")
    refresh: bool = Field(False, description="Re-process proposals already completed")


class JobStatus(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    job_status: str
    total_proposals: int
    processed_proposals: int
    failed_proposals: int
    started_at: datetime | None
    completed_at: datetime | None
    error_message: str | None
