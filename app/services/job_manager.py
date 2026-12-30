"""Runs at most one scraping job at a time inside the API process."""
import asyncio

from app.schemas.scraping import StartScrapingRequest
from app.services import pipeline_service


class JobManager:
    def __init__(self) -> None:
        self.job_id: int | None = None
        self.task: asyncio.Task | None = None
        self.resume: asyncio.Event | None = None
        self._lock = asyncio.Lock()

    def is_running(self, job_id: int | None = None) -> bool:
        running = self.task is not None and not self.task.done()
        return running and (job_id is None or job_id == self.job_id)

    async def start(self, request: StartScrapingRequest) -> int | None:
        async with self._lock:
            if self.is_running():
                return None
            self.job_id = await pipeline_service.create_job(request)
            self.resume = None if request.auto_continue else asyncio.Event()
            self.task = asyncio.create_task(
                pipeline_service.run_search_job(self.job_id, request, self.resume))
            return self.job_id

    def cancel(self) -> None:
        if self.task:
            self.task.cancel()


manager = JobManager()
