"""Logging utility using Rich for beautiful console logs and file logging."""

import logging
import sys
from pathlib import Path
from rich.logging import RichHandler


def setup_logger(
    name: str = "HelmetDetection",
    log_file: Path | str | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configures and returns a logger instance with Rich standard logging.

    Args:
        name: Name of the logger.
        log_file: Optional file path to save logs.
        level: Logging severity level.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.hasHandlers():
        logger.handlers.clear()

    rich_handler = RichHandler(
        rich_tracebacks=True,
        markup=True,
        show_time=True,
        show_path=False,
    )
    rich_handler.setLevel(level)
    formatter = logging.Formatter("%(message)s")
    rich_handler.setFormatter(formatter)
    logger.addHandler(rich_handler)

    if log_file:
        log_file_path = Path(log_file)
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file_path)
        file_formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(file_formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    return logger