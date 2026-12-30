from pydantic import BaseModel, ConfigDict


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    section: str
    document_name: str
    file_name: str
    document_type: str | None
    description: str | None
    preview_url: str | None
    extraction_status: str
    error_message: str | None
    page_count: int | None
