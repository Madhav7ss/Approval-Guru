from datetime import datetime

from sqlalchemy import (CheckConstraint, DateTime, Double, ForeignKey, Index, Integer, String,
                        func)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class LLMUsageLog(Base):
    __tablename__ = "llm_usage_logs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('reserved', 'committed', 'released', 'uncertain')",
            name="ck_llm_usage_logs_status",
        ),
        Index("ix_llm_usage_logs_proposal_status", "proposal_id", "status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    reservation_id: Mapped[str] = mapped_column(String(64), unique=True)
    proposal_id: Mapped[int] = mapped_column(
        ForeignKey("proposals.id", ondelete="CASCADE"), index=True
    )
    document_id: Mapped[int | None] = mapped_column(
        ForeignKey("proposal_documents.id", ondelete="SET NULL"), index=True
    )
    processing_stage: Mapped[str] = mapped_column(String(30), index=True)
    model: Mapped[str] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(20), index=True)
    reserved_cost_usd: Mapped[float] = mapped_column(Double)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    cached_input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    estimated_cost_usd: Mapped[float | None] = mapped_column(Double)
    reason: Mapped[str | None] = mapped_column(String(120))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
