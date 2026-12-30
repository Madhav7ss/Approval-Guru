import json
import logging
import sys

from app.core.config import get_settings


class JsonFormatter(logging.Formatter):
    """One JSON object per line. Never pass phone numbers or emails into log messages."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {"time": self.formatTime(record), "level": record.levelname,
                 "logger": record.name, "message": record.getMessage()}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=get_settings().log_level, handlers=[handler], force=True)
    for noisy in ("pdfminer", "httpx", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
