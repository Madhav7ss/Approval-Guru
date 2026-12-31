from sqlalchemy import Boolean, Double, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

JSONB_COMPAT = JSON().with_variant(JSONB(), "postgresql")


class ExtractedContact(Base):
    __tablename__ = "extracted_contacts"
    __table_args__ = (UniqueConstraint("document_id", "normalised_value", "page_number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    proposal_id: Mapped[int] = mapped_column(ForeignKey("proposals.id", ondelete="CASCADE"), index=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("proposal_documents.id", ondelete="CASCADE"), index=True)
    contact_value: Mapped[str] = mapped_column(String(320))
    normalised_value: Mapped[str] = mapped_column(String(320), index=True)
    contact_type: Mapped[str] = mapped_column(String(10), index=True)  # mobile | email
    page_number: Mapped[int]
    char_start: Mapped[int]
    char_end: Mapped[int]
    surrounding_text: Mapped[str] = mapped_column(Text)
    extraction_method: Mapped[str] = mapped_column(String(20))  # text | table | ocr | llm_text | llm_vision

    # Phase 9 separate reading & evidence fields
    initial_reading_value: Mapped[str | None] = mapped_column(String(60))
    high_dpi_reading_value: Mapped[str | None] = mapped_column(String(60))
    readings_agree: Mapped[bool | None] = mapped_column(Boolean)
    document_sub_section: Mapped[str | None] = mapped_column(String(200))
    evidence_verified: Mapped[bool | None] = mapped_column(Boolean)

    association = relationship("ContactAssociation", uselist=False, cascade="all, delete-orphan",
                               lazy="joined")
    document = relationship("ProposalDocument", lazy="joined")


class ContactAssociation(Base):
    __tablename__ = "contact_associations"

    id: Mapped[int] = mapped_column(primary_key=True)
    extracted_contact_id: Mapped[int] = mapped_column(
        ForeignKey("extracted_contacts.id", ondelete="CASCADE"), unique=True)
    associated_person_name: Mapped[str | None] = mapped_column(String(300))
    associated_designation: Mapped[str | None] = mapped_column(String(200))
    associated_organisation: Mapped[str | None] = mapped_column(String(500))
    association_category: Mapped[str] = mapped_column(String(40), index=True)
    confidence_level: Mapped[str] = mapped_column(String(10))
    confidence_score: Mapped[float]
    evidence_description: Mapped[str] = mapped_column(Text)
    evidence_text: Mapped[str] = mapped_column(Text)
    verification_status: Mapped[str] = mapped_column(String(30), default="unverified")

    # Phase 9 validity gate & LLM audit fields (legacy rows default safely to needs_review)
    validity_status: Mapped[str] = mapped_column(
        String(30), index=True, default="needs_review", server_default="needs_review"
    )
    matched_identity_name: Mapped[str | None] = mapped_column(String(300))
    document_sub_section: Mapped[str | None] = mapped_column(String(200))
    is_document_sealed: Mapped[bool] = mapped_column(
        Boolean, index=True, default=False, server_default="false"
    )
    seal_page_number: Mapped[int | None] = mapped_column(Integer)
    relation_to_proposal: Mapped[str | None] = mapped_column(String(40), index=True)
    co_applicant_confirmed: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false"
    )
    name_match_score: Mapped[float | None] = mapped_column(Double)
    org_match_score: Mapped[float | None] = mapped_column(Double)
    decision_reasons: Mapped[list[str] | None] = mapped_column(JSONB_COMPAT)
    decision_notes: Mapped[list[str] | None] = mapped_column(JSONB_COMPAT)
    llm_model: Mapped[str | None] = mapped_column(String(80))
    llm_reasoning: Mapped[str | None] = mapped_column(Text)
