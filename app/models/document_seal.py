from datetime import datetime

from sqlalchemy import (Boolean, DateTime, Double, ForeignKey, Integer, String, Text,
                        UniqueConstraint, func)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class DocumentSealVerification(Base):
    __tablename__ = "document_seal_verifications"
    __table_args__ = (UniqueConstraint("document_id", "page_number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("proposal_documents.id", ondelete="CASCADE"), index=True
    )
    page_number: Mapped[int] = mapped_column(Integer)
    sub_section_id: Mapped[str | None] = mapped_column(String(60), index=True)
    has_company_seal: Mapped[bool] = mapped_column(Boolean, default=False)
    has_government_seal: Mapped[bool] = mapped_column(Boolean, default=False)
    has_handwritten_signature: Mapped[bool] = mapped_column(Boolean, default=False)
    has_digital_signature: Mapped[bool] = mapped_column(Boolean, default=False)
    has_pdf_sig_field_hint: Mapped[bool] = mapped_column(Boolean, default=False)
    seal_text: Mapped[str | None] = mapped_column(Text)
    seal_matches_company: Mapped[bool] = mapped_column(Boolean, default=False)
    org_match_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    matched_organisation: Mapped[str | None] = mapped_column(String(500))
    signatory_name: Mapped[str | None] = mapped_column(String(300))
    signatory_designation: Mapped[str | None] = mapped_column(String(200))
    signed_date: Mapped[str | None] = mapped_column(String(40))
    confidence: Mapped[float] = mapped_column(Double)
    visual_evidence: Mapped[str] = mapped_column(Text)
    disclaimer: Mapped[str] = mapped_column(Text)
    llm_model: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
