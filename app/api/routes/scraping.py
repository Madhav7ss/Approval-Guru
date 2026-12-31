from fastapi import APIRouter, Body, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.connection import get_session
from app.models import ScrapingJob
from app.schemas.scraping import JobStatus, StartScrapingRequest
from app.services.job_manager import manager

router = APIRouter(prefix="/api/scraping", tags=["scraping"])


async def _job(job_id: int, session: AsyncSession) -> ScrapingJob:
    job = await session.get(ScrapingJob, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


@router.post("/start", status_code=202)
async def start(
    request: StartScrapingRequest = Body(default_factory=StartScrapingRequest),
) -> dict:
    job_id = await manager.start(request)
    if job_id is None:
        raise HTTPException(409, f"Job {manager.job_id} is still running")
    return {
        "job_id": job_id,
        "requested_count": request.max_proposals if request.max_proposals else "all",
        "next": "Type the CAPTCHA in the browser window and click Search",
    }


@router.post("/run", status_code=202)
async def run_with_count(
    count: int | None = Query(
        None, ge=0, description="Number of proposals to process; omit or 0 for all results"
    ),
    refresh: bool = Query(False, description="Re-process proposals already completed"),
) -> dict:
    """Start scraping using default filters. Omit `count` (or pass 0) to run all proposals."""
    request = StartScrapingRequest(max_proposals=count, refresh=refresh)
    job_id = await manager.start(request)
    if job_id is None:
        raise HTTPException(409, f"Job {manager.job_id} is still running")
    return {
        "job_id": job_id,
        "requested_count": count if count else "all",
        "refresh": refresh,
        "next": "Type the CAPTCHA in the browser window and click Search",
    }


@router.post("/{job_id}/continue")
async def resume(job_id: int) -> dict:
    if not manager.is_running(job_id):
        raise HTTPException(409, "Job is not running")
    manager.signal_resume()
    return {"job_id": job_id, "message": "Continuing once results are visible"}


@router.get("/{job_id}/status", response_model=JobStatus)
async def status(job_id: int, session: AsyncSession = Depends(get_session)):
    return await _job(job_id, session)


@router.post("/{job_id}/cancel")
async def cancel(job_id: int, session: AsyncSession = Depends(get_session)) -> dict:
    await _job(job_id, session)
    if not manager.is_running(job_id):
        raise HTTPException(409, "Job is not running")
    manager.cancel()
    return {"job_id": job_id, "message": "Cancelling"}
