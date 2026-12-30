from sqlalchemy import ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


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
    extraction_method: Mapped[str] = mapped_column(String(10))  # text | table | ocr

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
