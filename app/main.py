from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from app.api.routes import contacts, proposals, scraping
from app.api.security import require_api_key
from app.core.logging import setup_logging
from app.services.job_manager import manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    yield
    manager.cancel()


app = FastAPI(title="PARIVESH EC extraction", lifespan=lifespan)
for module in (scraping, proposals, contacts):
    app.include_router(module.router, dependencies=[Depends(require_api_key)])


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
