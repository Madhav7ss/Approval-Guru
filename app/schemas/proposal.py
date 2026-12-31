from pydantic import BaseModel, ConfigDict

from app.schemas.applicant import ApplicantOut, OrganisationOut
from app.schemas.document import DocumentOut


class ProposalOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    portal_proposal_id: str
    proposal_number: str | None
    single_window_number: str | None
    project_name: str | None
    organisation_name: str | None
    state: str | None
    district: str | None
    sector: str | None
    issuing_authority: str | None
    proposal_status: str | None
    submission_date: str | None
    detail_url: str | None
    processing_status: str


class ProposalDetail(ProposalOut):
    applicant: ApplicantOut | None
    organisation: OrganisationOut | None
    documents: list[DocumentOut]
