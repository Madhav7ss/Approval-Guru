from datetime import datetime

from sqlalchemy import DateTime, JSON, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

JSONB_COMPAT = JSON().with_variant(JSONB(), "postgresql")


class Proposal(Base):
    __tablename__ = "proposals"

    id: Mapped[int] = mapped_column(primary_key=True)
    portal_proposal_id: Mapped[str] = mapped_column(String(40), unique=True)
    proposal_number: Mapped[str | None] = mapped_column(String(120), unique=True)
    single_window_number: Mapped[str | None] = mapped_column(String(120), index=True)
    project_name: Mapped[str | None] = mapped_column(Text)
    organisation_name: Mapped[str | None] = mapped_column(String(500), index=True)
    state: Mapped[str | None] = mapped_column(String(100), index=True)
    district: Mapped[str | None] = mapped_column(String(100))
    sector: Mapped[str | None] = mapped_column(String(100), index=True)
    issuing_authority: Mapped[str | None] = mapped_column(String(50))
    proposal_status: Mapped[str | None] = mapped_column(String(200), index=True)
    submission_date: Mapped[str | None] = mapped_column(String(20))
    detail_url: Mapped[str | None] = mapped_column(Text)
    processing_status: Mapped[str] = mapped_column(String(30), default="pending")
    error_message: Mapped[str | None] = mapped_column(Text)
    identity_profile: Mapped[dict | None] = mapped_column(JSONB_COMPAT)
    identity_profile_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    raw_caf_text: Mapped[str | None] = mapped_column(Text)  # allowlisted non-phone CAF text only
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    applicant = relationship("Applicant", uselist=False, cascade="all, delete-orphan")
    organisation = relationship("Organisation", uselist=False, cascade="all, delete-orphan")
    documents = relationship("ProposalDocument", cascade="all, delete-orphan")
    usage_logs = relationship("LLMUsageLog", cascade="all, delete-orphan")
