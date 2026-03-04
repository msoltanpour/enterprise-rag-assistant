from typing import Optional

from loguru import logger as _logger

from core.config import get_settings

_configured = False


def setup_logging() -> None:
    global _configured
    if _configured:
        return
    settings = get_settings()
    # Remove default handlers and add JSON-serialized sink
    _logger.remove()
    _logger.add(
        sink=lambda msg: print(msg, end=""),
        level=settings.log_level.upper(),
        serialize=True,
    )
    _configured = True


def get_logger(name: Optional[str] = None):
    setup_logging()
    if name:
        return _logger.bind(logger=name)
    return _logger

