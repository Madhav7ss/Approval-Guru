from datetime import datetime

from sqlalchemy import DateTime, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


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
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    applicant = relationship("Applicant", uselist=False, cascade="all, delete-orphan")
    organisation = relationship("Organisation", uselist=False, cascade="all, delete-orphan")
    documents = relationship("ProposalDocument", cascade="all, delete-orphan")
