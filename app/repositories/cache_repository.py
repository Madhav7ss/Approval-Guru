"""PostgreSQL-backed two-layer DocumentCacheStore (Phase 9).

Layer A (`document_cache_entries`): global document-intrinsic cache reusable across proposals
when `(file_sha256, extraction_version, prompt_version, schema_version, text_model, vision_model)`
matches.

Layer B (`association_cache_entries`): proposal-specific association cache reusable ONLY when
Layer A matches AND `identity_profile_hash` matches exactly.
"""
from __future__ import annotations

from dataclasses import asdict

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import AssociationCacheEntryModel, DocumentCacheEntryModel
from app.services.page_triage_service import (AssociationCacheEntry, AssociationCacheKey,
                                              CachedAssociation, CachedContactRaw,
                                              DocumentCacheEntry, DocumentCacheKey,
                                              DocumentTriageResult, PageTriageInfo, SubSection)


def _serialise_triage(triage: DocumentTriageResult) -> dict:
    data = asdict(triage)
    for page in data["pages"]:
        page["image_filters"] = list(page["image_filters"])
    return data


def _deserialise_triage(data: dict) -> DocumentTriageResult:
    pages = [
        PageTriageInfo(
            **{
                **p,
                "image_filters": tuple(p.get("image_filters", ())),
            }
        )
        for p in data["pages"]
    ]
    sub_sections = [SubSection(**s) for s in data["sub_sections"]]
    return DocumentTriageResult(
        file_path=data["file_path"],
        file_sha256=data["file_sha256"],
        page_count=data["page_count"],
        tier=data["tier"],
        has_pdf_sig_field=data["has_pdf_sig_field"],
        pages=pages,
        sub_sections=sub_sections,
        text_contact_candidates=list(data["text_contact_candidates"]),
        vision_contact_candidates=list(data["vision_contact_candidates"]),
        seal_candidate_pages=list(data["seal_candidate_pages"]),
        deferred_vision_pages=list(data["deferred_vision_pages"]),
    )


def _serialise_document_entry(entry: DocumentCacheEntry) -> dict:
    return {
        "triage": _serialise_triage(entry.triage),
        "page_texts": {str(k): v for k, v in entry.page_texts.items()},
        "raw_contacts": [asdict(c) for c in entry.raw_contacts],
        "page_evidence": {str(k): v for k, v in entry.page_evidence.items()},
        "seal_results": list(entry.seal_results),
    }


def _deserialise_document_entry(row: DocumentCacheEntryModel) -> DocumentCacheEntry:
    payload = row.payload
    key = DocumentCacheKey(
        file_sha256=row.file_sha256,
        extraction_version=row.extraction_version,
        prompt_version=row.prompt_version,
        schema_version=row.schema_version,
        text_model=row.text_model,
        vision_model=row.vision_model,
    )
    return DocumentCacheEntry(
        key=key,
        source_proposal_id=row.source_proposal_id or 0,
        source_document_id=row.source_document_id or 0,
        triage=_deserialise_triage(payload["triage"]),
        page_texts={int(k): v for k, v in payload.get("page_texts", {}).items()},
        raw_contacts=[CachedContactRaw(**c) for c in payload.get("raw_contacts", [])],
        page_evidence={int(k): v for k, v in payload.get("page_evidence", {}).items()},
        seal_results=list(payload.get("seal_results", [])),
    )


def _deserialise_association_entry(
    row: AssociationCacheEntryModel, doc_row: DocumentCacheEntryModel
) -> AssociationCacheEntry:
    doc_key = DocumentCacheKey(
        file_sha256=doc_row.file_sha256,
        extraction_version=doc_row.extraction_version,
        prompt_version=doc_row.prompt_version,
        schema_version=doc_row.schema_version,
        text_model=doc_row.text_model,
        vision_model=doc_row.vision_model,
    )
    assoc_key = AssociationCacheKey(
        document_key=doc_key, identity_profile_hash=row.identity_profile_hash
    )
    return AssociationCacheEntry(
        key=assoc_key,
        source_proposal_id=row.source_proposal_id or 0,
        source_document_id=row.source_document_id or 0,
        associations=[CachedAssociation(**a) for a in row.payload.get("associations", [])],
    )


class PostgresDocumentCacheStore:
    """Two-layer SHA-256 cache store backed by PostgreSQL (also works on SQLite)."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def get_document_entry(self, key: DocumentCacheKey) -> DocumentCacheEntry | None:
        digest = key.as_digest()
        async with self._sessions() as session:
            row = (
                await session.scalars(
                    select(DocumentCacheEntryModel).where(
                        DocumentCacheEntryModel.cache_key_digest == digest
                    )
                )
            ).first()
            return _deserialise_document_entry(row) if row is not None else None

    async def put_document_entry(self, entry: DocumentCacheEntry) -> None:
        digest = entry.key.as_digest()
        model_row = DocumentCacheEntryModel(
            cache_key_digest=digest,
            file_sha256=entry.key.file_sha256,
            extraction_version=entry.key.extraction_version,
            prompt_version=entry.key.prompt_version,
            schema_version=entry.key.schema_version,
            text_model=entry.key.text_model,
            vision_model=entry.key.vision_model,
            source_proposal_id=entry.source_proposal_id,
            source_document_id=entry.source_document_id,
            payload=_serialise_document_entry(entry),
        )
        try:
            async with self._sessions() as session, session.begin():
                session.add(model_row)
        except IntegrityError:
            # Concurrent worker inserted the same Layer A cache key first; safe no-op.
            return

    async def get_association_entry(
        self, key: AssociationCacheKey
    ) -> AssociationCacheEntry | None:
        digest = key.as_digest()
        async with self._sessions() as session:
            row = (
                await session.scalars(
                    select(AssociationCacheEntryModel).where(
                        AssociationCacheEntryModel.cache_key_digest == digest,
                        AssociationCacheEntryModel.identity_profile_hash
                        == key.identity_profile_hash.strip().lower(),
                    )
                )
            ).first()
            if row is None:
                return None
            doc_row = await session.get(DocumentCacheEntryModel, row.document_cache_id)
            if doc_row is None:
                return None
            return _deserialise_association_entry(row, doc_row)

    async def put_association_entry(self, entry: AssociationCacheEntry) -> None:
        doc_digest = entry.key.document_key.as_digest()
        assoc_digest = entry.key.as_digest()
        profile_hash = entry.key.identity_profile_hash.strip().lower()
        try:
            async with self._sessions() as session, session.begin():
                doc_row = (
                    await session.scalars(
                        select(DocumentCacheEntryModel).where(
                            DocumentCacheEntryModel.cache_key_digest == doc_digest
                        )
                    )
                ).first()
                if doc_row is None:
                    raise ValueError(
                        "Cannot store Layer B association cache without matching Layer A document cache"
                    )
                session.add(
                    AssociationCacheEntryModel(
                        cache_key_digest=assoc_digest,
                        document_cache_id=doc_row.id,
                        identity_profile_hash=profile_hash,
                        source_proposal_id=entry.source_proposal_id,
                        source_document_id=entry.source_document_id,
                        payload={"associations": [asdict(a) for a in entry.associations]},
                    )
                )
        except IntegrityError:
            # Concurrent worker inserted the same Layer B cache key first; safe no-op.
            return
