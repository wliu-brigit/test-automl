"""Logging setup with rotating file handler (10MB max)."""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logging(log_dir: Path | None = None, level: int = logging.INFO) -> None:
    """Configure logging with both console and rotating file output.

    File handler: 10MB max per file, 3 backups (automl.log, automl.log.1, etc.)
    Console handler: same level, writes to stderr so stdout stays clean for results.
    """
    if log_dir is None:
        log_dir = Path(".")

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "automl.log"

    # Root logger for the automl package
    logger = logging.getLogger("automl")
    logger.setLevel(level)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Rotating file handler: 10MB, keep 3 backups
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    # Console handler (stderr so stdout stays clean)
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
