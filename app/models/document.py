from datetime import datetime

from sqlalchemy import (Boolean, DateTime, Double, ForeignKey, Integer, JSON, SmallInteger,
                        String, Text, UniqueConstraint, func)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

JSONB_COMPAT = JSON().with_variant(JSONB(), "postgresql")


class ProposalDocument(Base):
    __tablename__ = "proposal_documents"
    __table_args__ = (UniqueConstraint("proposal_id", "section", "document_name", "file_name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    proposal_id: Mapped[int] = mapped_column(ForeignKey("proposals.id", ondelete="CASCADE"), index=True)
    section: Mapped[str] = mapped_column(String(60))
    document_name: Mapped[str] = mapped_column(String(500))
    file_name: Mapped[str] = mapped_column(String(300), default="")
    document_type: Mapped[str | None] = mapped_column(String(20))
    description: Mapped[str | None] = mapped_column(Text)
    document_url: Mapped[str | None] = mapped_column(Text)
    preview_url: Mapped[str | None] = mapped_column(Text)
    file_path: Mapped[str | None] = mapped_column(Text)
    extraction_status: Mapped[str] = mapped_column(String(30), default="discovered")
    error_message: Mapped[str | None] = mapped_column(Text)
    page_count: Mapped[int | None]

    # Phase 9 LLM triage, cache metadata, page checkpoints & seal summary
    file_sha256: Mapped[str | None] = mapped_column(String(64), index=True)
    document_tier: Mapped[int | None] = mapped_column(SmallInteger)
    extraction_version: Mapped[str | None] = mapped_column(String(30))
    prompt_version: Mapped[str | None] = mapped_column(String(30))
    schema_version: Mapped[str | None] = mapped_column(String(30))
    cache_source_document_id: Mapped[int | None] = mapped_column(
        ForeignKey("proposal_documents.id", ondelete="SET NULL")
    )
    cached_identity_profile_hash: Mapped[str | None] = mapped_column(String(64))
    completed_pages: Mapped[list[int] | None] = mapped_column(JSONB_COMPAT)
    pending_pages: Mapped[list[int] | None] = mapped_column(JSONB_COMPAT)
    seal_completed_pages: Mapped[list[int] | None] = mapped_column(JSONB_COMPAT)
    seal_pending_pages: Mapped[list[int] | None] = mapped_column(JSONB_COMPAT)
    has_company_seal: Mapped[bool | None] = mapped_column(Boolean)
    has_government_seal: Mapped[bool | None] = mapped_column(Boolean)
    has_handwritten_signature: Mapped[bool | None] = mapped_column(Boolean)
    has_digital_signature: Mapped[bool | None] = mapped_column(Boolean)
    has_pdf_sig_field: Mapped[bool | None] = mapped_column(Boolean)
    seal_page_number: Mapped[int | None] = mapped_column(Integer)
    seal_text: Mapped[str | None] = mapped_column(Text)
    seal_matches_company: Mapped[bool | None] = mapped_column(Boolean)
    seal_signatory_name: Mapped[str | None] = mapped_column(String(300))
    seal_signatory_designation: Mapped[str | None] = mapped_column(String(200))
    seal_signed_date: Mapped[str | None] = mapped_column(String(40))
    seal_confidence: Mapped[float | None] = mapped_column(Double)
    seal_evidence: Mapped[str | None] = mapped_column(Text)
    llm_extraction_status: Mapped[str | None] = mapped_column(String(30), index=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    seal_verifications = relationship("DocumentSealVerification", cascade="all, delete-orphan")
