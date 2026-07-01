"""
utils/logger.py

Structured logging for the Clinical Differential Diagnosis pipeline.
Uses loguru for rich, leveled, coloured output with JSON sink support.
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from loguru import logger as _logger
from typing import Optional


# ─── Loguru sink format ────────────────────────────────────────────────────────

_CONSOLE_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
    "<level>{message}</level>"
)

_JSON_FORMAT = "{message}"  # loguru serializes via serialize=True


def setup_logger(
    log_dir: Optional[str] = "logs",
    log_level: str = "INFO",
    json_sink: bool = True,
    run_id: Optional[str] = None,
) -> None:
    """
    Configure loguru logger with console + optional JSON file sinks.

    Parameters
    ----------
    log_dir : str, optional
        Directory for log files. None disables file logging.
    log_level : str
        Minimum log level (DEBUG, INFO, WARNING, ERROR).
    json_sink : bool
        Whether to write structured JSON logs to file.
    run_id : str, optional
        Unique run identifier appended to log filenames.
    """
    _logger.remove()  # remove default stderr handler

    # Console sink
    _logger.add(
        sys.stdout,
        format=_CONSOLE_FORMAT,
        level=log_level,
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)

        timestamp = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")

        # Plain text file sink
        _logger.add(
            log_path / f"pipeline_{timestamp}.log",
            format=_CONSOLE_FORMAT,
            level=log_level,
            rotation="50 MB",
            retention="10 days",
            compression="gz",
            backtrace=True,
            diagnose=True,
        )

        # Structured JSON sink for downstream analysis
        if json_sink:
            _logger.add(
                log_path / f"pipeline_{timestamp}.jsonl",
                format=_JSON_FORMAT,
                level=log_level,
                serialize=True,
                rotation="50 MB",
                retention="10 days",
                compression="gz",
            )


def get_logger(name: str):
    """Return a loguru logger bound to the given module name."""
    return _logger.bind(name=name)


# ─── Pipeline step timer context manager ───────────────────────────────────────

import time
from contextlib import contextmanager


@contextmanager
def log_step(step_name: str, level: str = "INFO"):
    """
    Context manager that logs start/end of a pipeline step with timing.

    Example
    -------
    >>> with log_step("NER Extraction"):
    ...     run_ner()
    """
    log = get_logger("pipeline.step")
    start = time.perf_counter()
    log.log(level, f"[START] {step_name}")
    try:
        yield
        elapsed = time.perf_counter() - start
        log.log(level, f"[DONE]  {step_name} — {elapsed:.2f}s")
    except Exception as exc:
        elapsed = time.perf_counter() - start
        log.error(f"[FAIL]  {step_name} — {elapsed:.2f}s | {exc}")
        raise
