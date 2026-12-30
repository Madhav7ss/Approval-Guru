from datetime import datetime

from sqlalchemy import JSON, DateTime, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


class ScrapingJob(Base):
    __tablename__ = "scraping_jobs"

    id: Mapped[int] = mapped_column(primary_key=True)
    job_status: Mapped[str] = mapped_column(String(30), default="starting")
    search_configuration: Mapped[dict] = mapped_column(JSON)
    total_proposals: Mapped[int] = mapped_column(default=0)
    processed_proposals: Mapped[int] = mapped_column(default=0)
    failed_proposals: Mapped[int] = mapped_column(default=0)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_message: Mapped[str | None] = mapped_column(Text)
