from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, JSON, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base

JSONB_COMPAT = JSON().with_variant(JSONB(), "postgresql")


class DocumentCacheEntryModel(Base):
    __tablename__ = "document_cache_entries"

    id: Mapped[int] = mapped_column(primary_key=True)
    cache_key_digest: Mapped[str] = mapped_column(String(64), unique=True)
    file_sha256: Mapped[str] = mapped_column(String(64), index=True)
    extraction_version: Mapped[str] = mapped_column(String(30))
    prompt_version: Mapped[str] = mapped_column(String(30))
    schema_version: Mapped[str] = mapped_column(String(30))
    text_model: Mapped[str] = mapped_column(String(80))
    vision_model: Mapped[str] = mapped_column(String(80))
    source_proposal_id: Mapped[int | None] = mapped_column(
        ForeignKey("proposals.id", ondelete="SET NULL")
    )
    source_document_id: Mapped[int | None] = mapped_column(
        ForeignKey("proposal_documents.id", ondelete="SET NULL")
    )
    payload: Mapped[dict] = mapped_column(JSONB_COMPAT)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class AssociationCacheEntryModel(Base):
    __tablename__ = "association_cache_entries"

    id: Mapped[int] = mapped_column(primary_key=True)
    cache_key_digest: Mapped[str] = mapped_column(String(64), unique=True)
    document_cache_id: Mapped[int] = mapped_column(
        ForeignKey("document_cache_entries.id", ondelete="CASCADE"), index=True
    )
    identity_profile_hash: Mapped[str] = mapped_column(String(64), index=True)
    source_proposal_id: Mapped[int | None] = mapped_column(
        ForeignKey("proposals.id", ondelete="SET NULL")
    )
    source_document_id: Mapped[int | None] = mapped_column(
        ForeignKey("proposal_documents.id", ondelete="SET NULL")
    )
    payload: Mapped[dict] = mapped_column(JSONB_COMPAT)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
