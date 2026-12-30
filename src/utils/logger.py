"""
utils/logger.py

Structured logging for the Clinical Differential Diagnosis pipeline.
Uses loguru when installed; falls back cleanly to Python's stdlib logging so
lightweight environments and unit tests never crash on import.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    from loguru import logger as _loguru_logger
    _HAS_LOGURU = True
except ImportError:
    _loguru_logger = None
    _HAS_LOGURU = False


_CONSOLE_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
    "<level>{message}</level>"
)
_JSON_FORMAT = "{message}"


class _StdlibLoggerAdapter:
    """Minimal loguru-compatible wrapper around stdlib logging."""

    def __init__(self, logger: logging.Logger):
        self._logger = logger

    def bind(self, **kwargs):
        name = kwargs.get("name", self._logger.name)
        return _StdlibLoggerAdapter(logging.getLogger(name))

    def debug(self, msg: str, *args, **kwargs):
        self._logger.debug(msg, *args)

    def info(self, msg: str, *args, **kwargs):
        self._logger.info(msg, *args)

    def warning(self, msg: str, *args, **kwargs):
        self._logger.warning(msg, *args)

    def error(self, msg: str, *args, **kwargs):
        self._logger.error(msg, *args)

    def critical(self, msg: str, *args, **kwargs):
        self._logger.critical(msg, *args)

    def log(self, level: str | int, msg: str, *args, **kwargs):
        lvl = logging.getLevelName(level.upper()) if isinstance(level, str) else level
        if not isinstance(lvl, int):
            lvl = logging.INFO
        self._logger.log(lvl, msg, *args)


def setup_logger(
    log_dir: Optional[str] = "logs",
    log_level: str = "INFO",
    json_sink: bool = True,
    run_id: Optional[str] = None,
) -> None:
    """Configure structured sinks: console + rotating file + optional JSONL."""
    if _HAS_LOGURU:
        _loguru_logger.remove()
        _loguru_logger.add(
            sys.stdout,
            format=_CONSOLE_FORMAT,
            level=log_level.upper(),
            colorize=True,
            backtrace=True,
            diagnose=False,  # avoid leaking secrets/PHI via local frame variables
        )
        if log_dir is not None:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            timestamp = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
            _loguru_logger.add(
                log_path / f"pipeline_{timestamp}.log",
                format=_CONSOLE_FORMAT,
                level=log_level.upper(),
                rotation="50 MB",
                retention="10 days",
            )
            if json_sink:
                _loguru_logger.add(
                    log_path / f"pipeline_{timestamp}.jsonl",
                    format=_JSON_FORMAT,
                    level=log_level.upper(),
                    serialize=True,
                    rotation="50 MB",
                )
    else:
        level = getattr(logging, log_level.upper(), logging.INFO)
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
            stream=sys.stdout,
            force=True,
        )


def get_logger(name: str):
    """Return a logger bound to the given module name."""
    if _HAS_LOGURU:
        return _loguru_logger.bind(name=name)
    return _StdlibLoggerAdapter(logging.getLogger(name))


@contextmanager
def log_step(step_name: str, level: str = "INFO"):
    """Context manager that logs start/end of a pipeline step with timing."""
    log = get_logger("pipeline.step")
    start = time.perf_counter()
    log.log(level, f"[START] {step_name}")
    try:
        yield
        elapsed = time.perf_counter() - start
        log.log(level, f"[DONE]  {step_name} — {elapsed:.2f}s")
    except Exception as exc:
        elapsed = time.perf_counter() - start
        log.error(f"[FAIL]  {step_name} — {elapsed:.2f}s | {type(exc).__name__}: {exc}")
        raise
