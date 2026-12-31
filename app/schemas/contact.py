from pydantic import BaseModel, ConfigDict


class AssociationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    associated_person_name: str | None
    associated_designation: str | None
    associated_organisation: str | None
    association_category: str
    confidence_level: str
    confidence_score: float
    evidence_description: str
    evidence_text: str
    verification_status: str
    # Phase 10 validity & seal fields (internal prompts and llm_reasoning intentionally omitted)
    validity_status: str = "needs_review"
    relation_to_proposal: str | None = None
    matched_identity_name: str | None = None
    is_document_sealed: bool = False
    seal_page_number: int | None = None
    document_sub_section: str | None = None
    co_applicant_confirmed: bool = False
    decision_reasons: list[str] | None = None
    decision_notes: list[str] | None = None


class ContactOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    proposal_id: int
    document_id: int
    contact_value: str
    normalised_value: str
    contact_type: str
    page_number: int
    surrounding_text: str
    extraction_method: str
    evidence_verified: bool | None = None
    document_sub_section: str | None = None
    initial_reading_value: str | None = None
    high_dpi_reading_value: str | None = None
    readings_agree: bool | None = None
    association: AssociationOut | None
