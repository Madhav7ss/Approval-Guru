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
    association: AssociationOut | None
