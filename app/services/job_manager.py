"""Runs at most one scraping job at a time inside the API process.

On Windows, `uvicorn --reload` runs on a `SelectorEventLoop`, which cannot spawn
subprocesses (Playwright raises `NotImplementedError`). In that case the job runs
inside a dedicated daemon thread with its own `ProactorEventLoop` and its own
SQLAlchemy async engine/sessionmaker (disposed when the job exits).
"""
import asyncio
import sys
import threading

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.schemas.scraping import StartScrapingRequest
from app.services import pipeline_service


def _needs_proactor_thread() -> bool:
    if sys.platform != "win32":
        return False
    return not isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop)


class JobManager:
    def __init__(self) -> None:
        self.job_id: int | None = None
        self.task: asyncio.Task | None = None
        self.resume: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = asyncio.Lock()

    def is_running(self, job_id: int | None = None) -> bool:
        if self._thread is not None:
            running = self._thread.is_alive()
        else:
            running = self.task is not None and not self.task.done()
        return running and (job_id is None or job_id == self.job_id)

    async def start(self, request: StartScrapingRequest) -> int | None:
        async with self._lock:
            if self.is_running():
                return None
            self.job_id = await pipeline_service.create_job(request)
            if _needs_proactor_thread():
                ready = threading.Event()
                job_id = self.job_id

                def _runner() -> None:
                    loop = asyncio.ProactorEventLoop()
                    asyncio.set_event_loop(loop)
                    self._loop = loop
                    self.resume = None if request.auto_continue else asyncio.Event()

                    async def _execute() -> None:
                        job_engine = create_async_engine(
                            get_settings().database_url, pool_pre_ping=True
                        )
                        job_sessions = async_sessionmaker(job_engine, expire_on_commit=False)
                        try:
                            await pipeline_service.run_search_job(
                                job_id, request, self.resume, sessions=job_sessions
                            )
                        finally:
                            await job_engine.dispose()

                    self.task = loop.create_task(_execute())
                    ready.set()
                    try:
                        loop.run_until_complete(self.task)
                    except asyncio.CancelledError:
                        pass
                    finally:
                        loop.close()
                        self._loop = None

                self._thread = threading.Thread(
                    target=_runner, name=f"scraping-job-{job_id}", daemon=True
                )
                self._thread.start()
                ready.wait(timeout=5)
                return job_id

            self._thread = None
            self._loop = None
            self.resume = None if request.auto_continue else asyncio.Event()
            self.task = asyncio.create_task(
                pipeline_service.run_search_job(self.job_id, request, self.resume)
            )
            return self.job_id

    def signal_resume(self) -> None:
        if self.resume is None:
            return
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self.resume.set)
        else:
            self.resume.set()

    def cancel(self) -> None:
        if self.task is None:
            return
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self.task.cancel)
        else:
            self.task.cancel()


manager = JobManager()
