"""Stage 2: PDF page triage, sub-letter boundary detection, and two-layer SHA-256 caching.

Performs zero-LLM-cost PyMuPDF inspection before any OpenAI API calls:
- Streams SHA-256 digests for duplicate detection.
- Classifies documents into priority tiers (1, 2, 3).
- Classifies every page as `digital_text`, `scanned_or_layered`, or `drawing_only`,
  explicitly detecting MRC layered scans such as `CCITTFaxDecode` / `JBIG2Decode` masks.
- Detects approximate sub-letter boundaries inside multi-letter bundled PDFs.
- Selects candidate pages for future contact extraction and seal verification while
  strictly enforcing `MAX_VISION_PAGES_PER_DOC`.
- Provides injectable Layer A (global document-intrinsic) and Layer B (proposal-specific
  identity-association) cache interfaces that preserve target proposal/document FKs and
  never leak another proposal's identity associations.
"""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import pymupdf

from app.core.config import Settings
from app.schemas.llm_extraction import ProposalIdentityProfile
from app.services.pdf_extraction_service import MIN_TEXT_CHARS
from app.utils.text_processing import company_tokens, name_tokens
from app.utils.validators import EMAIL_RE, MOBILE_RE

DocumentTier = Literal[1, 2, 3]
PageKind = Literal["digital_text", "scanned_or_layered", "drawing_only"]
VisionDetail = Literal["low", "high"]

_HASH_CHUNK_BYTES = 65536
_MRC_FILTERS = ("CCITTFaxDecode", "JBIG2Decode")

_TIER_3_KEYWORDS = (
    "compliance", "lease deed", "lease document", "layout", "schematic", "drawing",
    "site map", "master layout", "survey map", ".kml", "kml",
)
_TIER_1_KEYWORDS = (
    "authoriz", "authoris", "undertaking", "declaration", "covering letter", "cover letter",
    "eds reply", "form-1a", "form 1a", "consent", "noc", "cte", "cto", "ec certificate",
    "environmental clearance", "pfr", "pre-feasibility", "pre feasibility",
)
_TIER_2_KEYWORDS = (
    "emp", "conceptual plan", "adequacy", "greenbelt", "green belt", "presentation",
    "budgetary",
)

_CONTACT_CUE_RE = re.compile(
    r"\b(mobile|mob|phone|ph|cell|contact|tel|telephone|whatsapp|e-?mail)\b", re.I
)
_LETTER_START_RE = re.compile(
    r"(^\s*(?:ref\.?(?:\s*no\.?)?|lt\.?\s*no\.?|letter\s*no\.?|date)\s*[:\-]|"
    r"^\s*to\s*[,:\n]|"
    r"\b(?:dear\s+sir|sir\s*/\s*madam|subject|sub\s*:|kind\s+attn)\b|"
    r"\b(?:letter\s+of\s+authori[sz]ation|undertaking|declaration|no\s+objection\s+certificate)\b)",
    re.I | re.M,
)
_SIGNATURE_SEAL_RE = re.compile(
    r"\b(yours\s+faithfully|yours\s+sincerely|thanking\s+you|"
    r"authori[sz]ed\s+signatory|managing\s+director|director|proprietor|"
    r"company\s+seal|office\s+seal|official\s+seal|seal|stamp|sd\s*/\-|"
    r"for\s+m/s\.?)\b",
    re.I,
)


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a PDF file using streaming reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def classify_document_tier(document_name: str, file_name: str = "") -> DocumentTier:
    """Assign document priority tier (1 = highest value, 3 = large/low-signal)."""
    combined = f"{document_name} {file_name}".lower()
    # Check Tier 3 first so "EC compliance" and "lease deed" are not misclassified as Tier 1.
    if any(kw in combined for kw in _TIER_3_KEYWORDS):
        return 3
    if any(kw in combined for kw in _TIER_1_KEYWORDS):
        return 1
    if any(kw in combined for kw in _TIER_2_KEYWORDS):
        return 2
    return 2


@dataclass(frozen=True)
class SubSection:
    """Approximate contiguous sub-letter or standalone document inside a PDF."""

    sub_section_id: str
    start_page: int
    end_page: int
    boundary_reason: str


@dataclass(frozen=True)
class PageTriageInfo:
    page_number: int  # 1-indexed
    kind: PageKind
    text_length: int
    image_count: int
    image_area_ratio: float
    has_mrc_layer: bool
    has_contact_cue: bool
    has_identity_cue: bool
    has_letter_start_cue: bool
    has_signature_seal_cue: bool
    sub_section_id: str
    recommended_detail: VisionDetail | None = None
    image_filters: tuple[str, ...] = ()


@dataclass(frozen=True)
class DocumentTriageResult:
    file_path: str
    file_sha256: str
    page_count: int
    tier: DocumentTier
    has_pdf_sig_field: bool
    pages: list[PageTriageInfo]
    sub_sections: list[SubSection]
    text_contact_candidates: list[int]
    vision_contact_candidates: list[int]
    seal_candidate_pages: list[int]
    deferred_vision_pages: list[int]


def _page_image_filters(doc: pymupdf.Document, page: pymupdf.Page) -> tuple[str, ...]:
    filters: list[str] = []
    for img in page.get_images(full=True):
        # Tuple layout: (xref, smask, width, height, bpc, colorspace, alt, name, filter, ...)
        filter_name = img[8] if len(img) > 8 and img[8] else ""
        if filter_name:
            filters.append(str(filter_name))
        else:
            xref = img[0]
            try:
                key_type, val = doc.xref_get_key(xref, "Filter")
                if key_type != "null" and val:
                    filters.append(str(val).lstrip("/"))
            except Exception:
                pass
    return tuple(dict.fromkeys(filters))


def _has_mrc_layer(page: pymupdf.Page, filters: tuple[str, ...]) -> bool:
    if any(mrc in f for f in filters for mrc in _MRC_FILTERS):
        return True
    images = page.get_images(full=True)
    # Multi-layer mask heuristic: >= 2 images with at least one 1-bit stencil/mask layer.
    return len(images) >= 2 and any(len(img) > 4 and img[4] == 1 for img in images)


def _image_area_ratio(page: pymupdf.Page) -> float:
    area = abs(page.rect)
    if area <= 0:
        return 0.0
    covered = 0.0
    for info in page.get_image_info():
        bbox = info.get("bbox")
        if bbox:
            covered += abs(pymupdf.Rect(bbox) & page.rect)
    return min(1.0, covered / area)


def _detect_pdf_signature_field(doc: pymupdf.Document) -> bool:
    """Detect presence of AcroForm /Sig fields or /ByteRange signatures (non-cryptographic)."""
    try:
        for page in doc:
            for widget in page.widgets() or ():
                if (getattr(widget, "field_type_string", "") or "").lower() == "signature":
                    return True
        cat_xref = doc.pdf_catalog()
        acro_type, acro_val = doc.xref_get_key(cat_xref, "AcroForm")
        if acro_type != "null" and "SigFlags" in str(acro_val):
            return True
    except Exception:
        return False
    return False


def _identity_keywords(profile: ProposalIdentityProfile | None) -> set[str]:
    if profile is None:
        return set()
    keywords: set[str] = set()
    for name in (
        *profile.company_names,
        *profile.co_applicant_entities,
        *profile.parent_organisations,
    ):
        keywords.update(company_tokens(name))
    for person in profile.key_people:
        keywords.update(t for t in name_tokens(person.name) if len(t) > 2)
    for email in profile.known_emails:
        if email and email.strip():
            keywords.add(email.strip().lower())
    return keywords


def _classify_page_kind(
    *,
    text_length: int,
    image_count: int,
    area_ratio: float,
    has_mrc: bool,
    has_drawings: bool,
) -> PageKind:
    if has_mrc:
        return "scanned_or_layered"
    if text_length < MIN_TEXT_CHARS:
        if image_count > 0 and (area_ratio > 0.05 or image_count >= 1):
            return "scanned_or_layered"
        if has_drawings:
            return "drawing_only"
        return "drawing_only"
    if text_length < 600 and area_ratio > 0.40:
        return "scanned_or_layered"
    return "digital_text"


def _select_vision_pages(
    scanned_pages: list[int],
    max_vision_pages: int,
) -> tuple[list[int], list[int], dict[int, VisionDetail]]:
    """Select scanned pages within `max_vision_pages` with first/last priority."""
    if max_vision_pages <= 0 or not scanned_pages:
        return [], list(scanned_pages), {}
    ordered = sorted(set(scanned_pages))
    if len(ordered) <= 5 and len(ordered) <= max_vision_pages:
        details = {p: "high" for p in ordered}
        return ordered, [], details

    # Large scanned PDF: prioritise first 2 + last 2 pages at high detail.
    priority: list[int] = []
    for p in (*ordered[:2], *ordered[-2:]):
        if p not in priority and len(priority) < max_vision_pages:
            priority.append(p)
    details: dict[int, VisionDetail] = {p: "high" for p in priority}

    remaining_slots = max_vision_pages - len(priority)
    middle = [p for p in ordered if p not in priority]
    selected_middle: list[int] = []
    if remaining_slots > 0 and middle:
        if len(middle) <= remaining_slots:
            selected_middle = list(middle)
        else:
            # Spread evenly across middle pages so low-detail sweep samples the whole PDF.
            step = (len(middle) - 1) / max(1, remaining_slots - 1) if remaining_slots > 1 else 0
            picked_indices = sorted({round(i * step) for i in range(remaining_slots)})
            selected_middle = [middle[i] for i in picked_indices][:remaining_slots]
        for p in selected_middle:
            details[p] = "low"

    selected = sorted(priority + selected_middle)
    selected_set = set(selected)
    deferred = [p for p in ordered if p not in selected_set]
    return selected, deferred, details


def triage_pdf(
    path: str | Path,
    *,
    document_name: str = "",
    file_name: str = "",
    max_vision_pages: int = 15,
    identity_profile: ProposalIdentityProfile | None = None,
    file_sha256: str | None = None,
) -> DocumentTriageResult:
    """Inspect a PDF locally via PyMuPDF without making any LLM API calls."""
    pdf_path = Path(path)
    sha = file_sha256 or compute_file_sha256(pdf_path)
    tier = classify_document_tier(document_name, file_name or pdf_path.name)
    id_keywords = _identity_keywords(identity_profile)

    raw_pages: list[dict] = []
    with pymupdf.open(pdf_path) as doc:
        has_sig_field = _detect_pdf_signature_field(doc)
        for index, page in enumerate(doc):
            page_no = index + 1
            text = page.get_text("text", sort=True) or ""
            stripped = text.strip()
            images = page.get_images(full=True)
            filters = _page_image_filters(doc, page)
            mrc = _has_mrc_layer(page, filters)
            area_ratio = _image_area_ratio(page)
            has_drawings = bool(page.get_drawings()) if len(stripped) < MIN_TEXT_CHARS else False
            kind = _classify_page_kind(
                text_length=len(stripped),
                image_count=len(images),
                area_ratio=area_ratio,
                has_mrc=mrc,
                has_drawings=has_drawings,
            )
            lowered = stripped.lower()
            has_contact_cue = bool(
                EMAIL_RE.search(stripped)
                or MOBILE_RE.search(stripped)
                or _CONTACT_CUE_RE.search(stripped)
            )
            has_identity_cue = any(kw in lowered for kw in id_keywords) if id_keywords else False
            top_slice = stripped[:500]
            has_letter_start = bool(_LETTER_START_RE.search(top_slice))
            has_sig_seal = bool(_SIGNATURE_SEAL_RE.search(stripped))
            raw_pages.append(
                {
                    "page_number": page_no,
                    "kind": kind,
                    "text_length": len(stripped),
                    "image_count": len(images),
                    "image_area_ratio": area_ratio,
                    "has_mrc_layer": mrc,
                    "image_filters": filters,
                    "has_contact_cue": has_contact_cue,
                    "has_identity_cue": has_identity_cue,
                    "has_letter_start_cue": has_letter_start,
                    "has_signature_seal_cue": has_sig_seal,
                }
            )

    # Detect contiguous sub-letter boundaries.
    sub_sections: list[SubSection] = []
    current_idx = 0
    current_start = 1
    current_reason = "document_start"
    assigned_ids: list[str] = []
    prev_ended_letter = False
    for idx, info in enumerate(raw_pages):
        page_no = info["page_number"]
        starts_new = False
        reason = ""
        if idx > 0:
            if prev_ended_letter and info["has_letter_start_cue"]:
                starts_new = True
                reason = "after_signature_and_letter_header"
            elif info["kind"] == "digital_text" and info["has_letter_start_cue"] and prev_ended_letter:
                starts_new = True
                reason = "new_letter_header"
            elif info["kind"] == "scanned_or_layered" and raw_pages[idx - 1]["kind"] == "digital_text":
                starts_new = True
                reason = "digital_to_scanned_transition"
            elif info["kind"] == "digital_text" and raw_pages[idx - 1]["kind"] == "scanned_or_layered":
                starts_new = True
                reason = "scanned_to_digital_transition"
        if starts_new:
            sub_sections.append(
                SubSection(
                    sub_section_id=f"sec-{current_idx + 1}",
                    start_page=current_start,
                    end_page=page_no - 1,
                    boundary_reason=current_reason,
                )
            )
            current_idx += 1
            current_start = page_no
            current_reason = reason
        assigned_ids.append(f"sec-{current_idx + 1}")
        prev_ended_letter = info["has_signature_seal_cue"]

    if raw_pages:
        sub_sections.append(
            SubSection(
                sub_section_id=f"sec-{current_idx + 1}",
                start_page=current_start,
                end_page=raw_pages[-1]["page_number"],
                boundary_reason=current_reason,
            )
        )

    scanned_pages = [p["page_number"] for p in raw_pages if p["kind"] == "scanned_or_layered"]
    vision_selected, deferred_vision, vision_details = _select_vision_pages(
        scanned_pages, max_vision_pages
    )

    pages: list[PageTriageInfo] = []
    for info, sub_id in zip(raw_pages, assigned_ids):
        pno = info["page_number"]
        pages.append(
            PageTriageInfo(
                page_number=pno,
                kind=info["kind"],
                text_length=info["text_length"],
                image_count=info["image_count"],
                image_area_ratio=info["image_area_ratio"],
                has_mrc_layer=info["has_mrc_layer"],
                has_contact_cue=info["has_contact_cue"],
                has_identity_cue=info["has_identity_cue"],
                has_letter_start_cue=info["has_letter_start_cue"],
                has_signature_seal_cue=info["has_signature_seal_cue"],
                sub_section_id=sub_id,
                recommended_detail=vision_details.get(pno),
                image_filters=info["image_filters"],
            )
        )

    text_candidates = [
        p.page_number
        for p in pages
        if p.kind == "digital_text" and (p.has_contact_cue or p.has_identity_cue)
    ]

    seal_candidates_set: set[int] = set()
    if pages:
        seal_candidates_set.add(pages[0].page_number)
        seal_candidates_set.add(pages[-1].page_number)
    for sec in sub_sections:
        seal_candidates_set.add(sec.end_page)
    for p in pages:
        if p.has_signature_seal_cue:
            seal_candidates_set.add(p.page_number)

    return DocumentTriageResult(
        file_path=str(pdf_path),
        file_sha256=sha,
        page_count=len(pages),
        tier=tier,
        has_pdf_sig_field=has_sig_field,
        pages=pages,
        sub_sections=sub_sections,
        text_contact_candidates=text_candidates,
        vision_contact_candidates=vision_selected,
        seal_candidate_pages=sorted(seal_candidates_set),
        deferred_vision_pages=deferred_vision,
    )


def render_page_png(path: str | Path, page_number: int, *, dpi: int = 180) -> bytes:
    """Render a 1-indexed PDF page to PNG bytes, compositing all image/MRC layers."""
    with pymupdf.open(Path(path)) as doc:
        if page_number < 1 or page_number > doc.page_count:
            raise ValueError(f"Page number {page_number} out of range (1..{doc.page_count})")
        return doc[page_number - 1].get_pixmap(dpi=dpi).tobytes("png")


# ---------------------------------------------------------------------------
# Two-layer SHA-256 cache interfaces (Layer A: global doc, Layer B: proposal)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DocumentCacheKey:
    """Layer A key: global document-intrinsic analysis cache (proposal-independent)."""

    file_sha256: str
    extraction_version: str
    prompt_version: str
    schema_version: str
    text_model: str
    vision_model: str

    @classmethod
    def from_settings(cls, file_sha256: str, settings: Settings) -> "DocumentCacheKey":
        return cls(
            file_sha256=file_sha256.strip().lower(),
            extraction_version=settings.extraction_version.strip(),
            prompt_version=settings.prompt_version.strip(),
            schema_version=settings.schema_version.strip(),
            text_model=settings.openai_model_text.strip(),
            vision_model=settings.openai_model_vision.strip(),
        )

    def as_digest(self) -> str:
        payload = {
            "file_sha256": self.file_sha256,
            "extraction_version": self.extraction_version,
            "prompt_version": self.prompt_version,
            "schema_version": self.schema_version,
            "text_model": self.text_model,
            "vision_model": self.vision_model,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AssociationCacheKey:
    """Layer B key: proposal-specific identity association cache."""

    document_key: DocumentCacheKey
    identity_profile_hash: str

    def __post_init__(self) -> None:
        if not self.identity_profile_hash or not self.identity_profile_hash.strip():
            raise ValueError("identity_profile_hash is required for Layer B cache key")

    def as_digest(self) -> str:
        payload = {
            "document_key": self.document_key.as_digest(),
            "identity_profile_hash": self.identity_profile_hash.strip().lower(),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedContactRaw:
    """Document-intrinsic contact record (independent of proposal identity)."""

    raw_value: str
    normalised_value: str
    contact_type: Literal["mobile", "email"]
    page_number: int
    extraction_method: str
    surrounding_text: str = ""
    evidence_quote: str = ""
    document_sub_section: str | None = None
    initial_reading_value: str | None = None
    high_dpi_reading_value: str | None = None
    readings_agree: bool | None = None
    char_start: int = 0
    char_end: int = 0


@dataclass(frozen=True)
class CachedAssociation:
    """Proposal-specific association record scoped to one identity_profile_hash."""

    normalised_value: str
    page_number: int
    associated_person_name: str | None = None
    associated_designation: str | None = None
    associated_organisation: str | None = None
    association_category: str = "Unknown Association"
    confidence_level: str = "Low"
    confidence_score: float = 0.0
    evidence_description: str = ""
    evidence_text: str = ""
    verification_status: str = "unverified"
    validity_status: str = "needs_review"
    matched_identity_name: str | None = None
    document_sub_section: str | None = None
    is_document_sealed: bool = False
    seal_page_number: int | None = None
    llm_model: str | None = None
    llm_reasoning: str | None = None


@dataclass(frozen=True)
class DocumentCacheEntry:
    """Layer A payload: reusable across proposals when DocumentCacheKey matches."""

    key: DocumentCacheKey
    source_proposal_id: int
    source_document_id: int
    triage: DocumentTriageResult
    page_texts: dict[int, str] = field(default_factory=dict)
    raw_contacts: list[CachedContactRaw] = field(default_factory=list)
    page_evidence: dict[int, str] = field(default_factory=dict)
    seal_results: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class AssociationCacheEntry:
    """Layer B payload: reusable ONLY when AssociationCacheKey (incl. profile hash) matches."""

    key: AssociationCacheKey
    source_proposal_id: int
    source_document_id: int
    associations: list[CachedAssociation] = field(default_factory=list)


@dataclass(frozen=True)
class MaterializedContact:
    proposal_id: int
    document_id: int
    contact: CachedContactRaw


@dataclass(frozen=True)
class MaterializedAssociation:
    proposal_id: int
    document_id: int
    association: CachedAssociation


@dataclass(frozen=True)
class CopiedDocumentAnalysis:
    """Cache-hit result safely rebound to the target proposal and document FKs."""

    target_proposal_id: int
    target_document_id: int
    cache_source_document_id: int
    layer_a_hit: bool
    layer_b_hit: bool
    needs_association_rerun: bool
    triage: DocumentTriageResult
    page_texts: dict[int, str]
    page_evidence: dict[int, str]
    seal_results: list[dict]
    contacts: list[MaterializedContact]
    associations: list[MaterializedAssociation]


@runtime_checkable
class DocumentCacheStore(Protocol):
    """Injectable two-layer cache store (Phase 9 provides a PostgreSQL-backed adapter)."""

    async def get_document_entry(self, key: DocumentCacheKey) -> DocumentCacheEntry | None: ...

    async def put_document_entry(self, entry: DocumentCacheEntry) -> None: ...

    async def get_association_entry(
        self, key: AssociationCacheKey
    ) -> AssociationCacheEntry | None: ...

    async def put_association_entry(self, entry: AssociationCacheEntry) -> None: ...


class InMemoryDocumentCacheStore:
    """In-memory two-layer cache store for Phase 4 and unit tests."""

    def __init__(self) -> None:
        self._documents: dict[str, DocumentCacheEntry] = {}
        self._associations: dict[str, AssociationCacheEntry] = {}

    async def get_document_entry(self, key: DocumentCacheKey) -> DocumentCacheEntry | None:
        return self._documents.get(key.as_digest())

    async def put_document_entry(self, entry: DocumentCacheEntry) -> None:
        self._documents[entry.key.as_digest()] = deepcopy(entry)

    async def get_association_entry(
        self, key: AssociationCacheKey
    ) -> AssociationCacheEntry | None:
        return self._associations.get(key.as_digest())

    async def put_association_entry(self, entry: AssociationCacheEntry) -> None:
        self._associations[entry.key.as_digest()] = deepcopy(entry)


async def resolve_document_cache(
    store: DocumentCacheStore,
    *,
    file_sha256: str,
    target_proposal_id: int,
    target_document_id: int,
    settings: Settings,
    identity_profile_hash: str | None = None,
) -> CopiedDocumentAnalysis | None:
    """Resolve Layer A (global doc) and optional Layer B (proposal association) caches.

    Always copies results into fresh target-FK-bound objects and preserves
    `cache_source_document_id`. Never returns another proposal's identity associations
    when `identity_profile_hash` is missing or differs.
    """
    doc_key = DocumentCacheKey.from_settings(file_sha256, settings)
    doc_entry = await store.get_document_entry(doc_key)
    if doc_entry is None:
        return None

    assoc_entry: AssociationCacheEntry | None = None
    if identity_profile_hash:
        assoc_key = AssociationCacheKey(
            document_key=doc_key, identity_profile_hash=identity_profile_hash
        )
        assoc_entry = await store.get_association_entry(assoc_key)

    contacts = [
        MaterializedContact(
            proposal_id=target_proposal_id,
            document_id=target_document_id,
            contact=deepcopy(item),
        )
        for item in doc_entry.raw_contacts
    ]
    associations = (
        [
            MaterializedAssociation(
                proposal_id=target_proposal_id,
                document_id=target_document_id,
                association=deepcopy(item),
            )
            for item in assoc_entry.associations
        ]
        if assoc_entry is not None
        else []
    )
    return CopiedDocumentAnalysis(
        target_proposal_id=target_proposal_id,
        target_document_id=target_document_id,
        cache_source_document_id=doc_entry.source_document_id,
        layer_a_hit=True,
        layer_b_hit=assoc_entry is not None,
        needs_association_rerun=assoc_entry is None,
        triage=deepcopy(doc_entry.triage),
        page_texts=deepcopy(doc_entry.page_texts),
        page_evidence=deepcopy(doc_entry.page_evidence),
        seal_results=deepcopy(doc_entry.seal_results),
        contacts=contacts,
        associations=associations,
    )
