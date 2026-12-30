from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://parivesh:change-me@localhost:5433/parivesh"
    api_key: str = ""
    portal_url: str = "https://parivesh.nic.in/newupgrade/"
    headless: bool = False
    captcha_timeout_seconds: int = 600
    navigation_timeout_seconds: int = 90
    request_delay_seconds: float = 3.0
    data_dir: Path = Path("data")
    tesseract_cmd: str = ""
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
