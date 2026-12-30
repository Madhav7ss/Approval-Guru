from pydantic import BaseModel, ConfigDict


class ApplicantOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    applicant_name: str | None
    designation: str | None
    mobile_number: str | None
    email: str | None
    address: str | None


class OrganisationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    organisation_name: str | None
    address: str | None
    email: str | None
    mobile_number: str | None
    landline_number: str | None
