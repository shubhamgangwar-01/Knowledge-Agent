"""
Centralised loguru-based logger with file rotation and rich console output.
Call `get_logger(__name__)` in every module.
"""

import sys
from pathlib import Path

from loguru import logger as _root_logger

_configured = False


def _configure(log_level: str = "INFO", log_dir: Path | None = None) -> None:
    global _configured
    if _configured:
        return

    _root_logger.remove()

    # Console handler — human-readable with colours
    _root_logger.add(
        sys.stderr,
        level=log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>"
        ),
        colorize=True,
    )

    # File handler — JSON-lines for machine parsing
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        _root_logger.add(
            log_dir / "pipeline_{time:YYYY-MM-DD}.log",
            level="DEBUG",
            format="{time:YYYY-MM-DDTHH:mm:ss.SSS}Z | {level} | {name}:{line} | {message}",
            rotation="100 MB",
            retention="30 days",
            compression="gz",
            serialize=False,
        )

    _configured = True


def setup_logging(log_level: str = "INFO", log_dir: Path | None = None) -> None:
    """Call once from the entry-point (main script / FastAPI lifespan)."""
    _configure(log_level=log_level, log_dir=log_dir)


def get_logger(name: str):
    """Return a named child logger. Usage: logger = get_logger(__name__)"""
    if not _configured:
        _configure()
    return _root_logger.bind(name=name)
