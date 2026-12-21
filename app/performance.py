"""Opt-in, privacy-safe timings for application performance investigation."""

from __future__ import annotations

import functools
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")
_LOGGER = logging.getLogger("causalguard.performance")


def enabled() -> bool:
    return os.environ.get("CAUSALGUARD_PERFORMANCE", "").lower() in {
        "1", "true", "yes",
    }


def record_measurement(
    name: str,
    duration_ms: float,
    *,
    payload_size_bytes: int | None = None,
) -> None:
    if not enabled():
        return
    if payload_size_bytes is None:
        _LOGGER.info("performance operation=%s duration_ms=%.3f", name, duration_ms)
    else:
        _LOGGER.info(
            "performance operation=%s duration_ms=%.3f payload_size_bytes=%d",
            name,
            duration_ms,
            payload_size_bytes,
        )


def record_payload_size(name: str, payload_size_bytes: int) -> None:
    if enabled():
        _LOGGER.info(
            "performance operation=%s payload_size_bytes=%d",
            name,
            payload_size_bytes,
        )


def measure_call(
    name: str,
    call: Callable[[], R],
    *,
    payload_size_bytes: int | None = None,
) -> R:
    if not enabled():
        return call()
    started = time.perf_counter()
    try:
        return call()
    finally:
        record_measurement(
            name,
            (time.perf_counter() - started) * 1000,
            payload_size_bytes=payload_size_bytes,
        )


def measure_page(name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            return measure_call(name, lambda: function(*args, **kwargs))

        return wrapped

    return decorate


def file_size_bytes(path: Path) -> int | None:
    if not enabled():
        return None
    try:
        return path.stat().st_size
    except OSError:
        return None
