"""Nonblocking progress heartbeats for an in-flight video analysis session."""

from __future__ import annotations

import threading
import time
from typing import Callable


class AnalysisSessionHeartbeat:
    """Coalesce frame progress and persist it from a daemon writer thread.

    ``submit`` only replaces an in-memory latest-value slot and wakes the
    writer; it never opens a database connection or waits for PostgreSQL.
    """

    def __init__(
        self,
        session_id: str,
        *,
        write_progress: Callable[[str, int, float], None] | None = None,
        interval_seconds: float = 2.0,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("Heartbeat interval must be positive.")
        if write_progress is None:
            from video_library import record_video_analysis_progress

            write_progress = record_video_analysis_progress
        self.session_id = str(session_id)
        self.interval_seconds = float(interval_seconds)
        self._write_progress = write_progress
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._latest: tuple[int, float] | None = None
        self.last_error_code: str | None = None
        self._thread = threading.Thread(
            target=self._run,
            name=f"causalguard-analysis-heartbeat-{self.session_id[:8]}",
            daemon=True,
        )
        self._thread.start()

    def submit(self, frame_number: int, time_seconds: float) -> bool:
        """Queue the newest frame position without waiting for I/O."""
        if self._stopping.is_set():
            return False
        with self._lock:
            self._latest = (int(frame_number), float(time_seconds))
        self._wake.set()
        return True

    def _take_latest(self) -> tuple[int, float] | None:
        with self._lock:
            latest = self._latest
            self._latest = None
            return latest

    def _persist_latest(self) -> None:
        latest = self._take_latest()
        if latest is None:
            return
        try:
            self._write_progress(self.session_id, latest[0], latest[1])
            self.last_error_code = None
        except Exception as exc:  # keep the video-processing thread isolated
            self.last_error_code = type(exc).__name__

    def _run(self) -> None:
        last_write = 0.0
        while True:
            wait_for = max(0.0, self.interval_seconds - (time.monotonic() - last_write))
            self._wake.wait(wait_for if wait_for else 0.1)
            self._wake.clear()
            if self._stopping.is_set():
                self._persist_latest()
                return
            with self._lock:
                has_latest = self._latest is not None
            if has_latest and time.monotonic() - last_write >= self.interval_seconds:
                self._persist_latest()
                last_write = time.monotonic()

    def stop(self, timeout_seconds: float = 2.0) -> bool:
        """Stop the writer after its final coalesced update, with a bounded join."""
        self._stopping.set()
        self._wake.set()
        self._thread.join(max(0.0, timeout_seconds))
        return not self._thread.is_alive()
