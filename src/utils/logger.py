"""
utils/logger.py

Structured logging for the Clinical Differential Diagnosis pipeline.
Uses loguru for rich, leveled, coloured output with JSON sink support.
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

try:
    from loguru import logger as _logger
    LOGURU_AVAILABLE = True
except ImportError:
    LOGURU_AVAILABLE = False
    _logger = None

_CONSOLE_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
    "<level>{message}</level>"
)

_JSON_FORMAT = "{message}"


def setup_logger(
    log_dir: Optional[str] = "logs",
    log_level: str = "INFO",
    json_sink: bool = True,
    run_id: Optional[str] = None,
) -> None:
    if LOGURU_AVAILABLE:
        _logger.remove()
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
            _logger.add(
                log_path / f"pipeline_{timestamp}.log",
                format=_CONSOLE_FORMAT,
                level=log_level,
                rotation="50 MB",
                retention="10 days",
            )
            if json_sink:
                _logger.add(
                    log_path / f"pipeline_{timestamp}.jsonl",
                    format=_JSON_FORMAT,
                    level=log_level,
                    serialize=True,
                    rotation="50 MB",
                )
    else:
        logging.basicConfig(
            level=getattr(logging, log_level.upper(), logging.INFO),
            format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
            stream=sys.stdout,
        )


class FallbackLoggerAdapter:
    """Wrapper around stdlib logging to mimic loguru API."""
    def __init__(self, logger: logging.Logger):
        self._logger = logger

    def debug(self, msg, *args, **kwargs): self._logger.debug(msg, *args, **kwargs)
    def info(self, msg, *args, **kwargs): self._logger.info(msg, *args, **kwargs)
    def warning(self, msg, *args, **kwargs): self._logger.warning(msg, *args, **kwargs)
    def error(self, msg, *args, **kwargs): self._logger.error(msg, *args, **kwargs)
    def log(self, level, msg, *args, **kwargs):
        lvl = getattr(logging, level.upper(), logging.INFO) if isinstance(level, str) else level
        self._logger.log(lvl, msg, *args, **kwargs)
    def bind(self, **kwargs): return self


def get_logger(name: str):
    """Return a loguru logger bound to module name or fallback adapter."""
    if LOGURU_AVAILABLE and _logger is not None:
        return _logger.bind(name=name)
    std_log = logging.getLogger(name)
    return FallbackLoggerAdapter(std_log)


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
