class ScraperError(Exception):
    """Base error for scraping problems."""


class PortalStructureError(ScraperError):
    """The portal did not look the way the scraper expects (selector missing)."""


class CaptchaTimeoutError(ScraperError):
    """The user did not complete the CAPTCHA and search in time."""


class DocumentRetrievalError(ScraperError):
    """A document preview could not be retrieved."""
