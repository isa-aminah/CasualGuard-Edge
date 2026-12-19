"""Process-scoped database initialization for the Streamlit application."""

from dataclasses import dataclass, field
from threading import RLock

import streamlit as st

from app.performance import measure_call
from video_library import database_configuration_fingerprint, initialize_database


@dataclass
class _InitializationState:
    fingerprint: str | None = None
    migrations: tuple[str, ...] = ()
    lock: RLock = field(default_factory=RLock)


@st.cache_resource(show_spinner=False)
def _process_initialization_state() -> _InitializationState:
    return _InitializationState()


def initialize_database_once_per_configuration() -> list[str]:
    """Run migrations once per process and effective database configuration."""
    fingerprint = database_configuration_fingerprint()
    state = _process_initialization_state()
    with state.lock:
        if state.fingerprint != fingerprint:
            migrations = tuple(measure_call("db.initialize", initialize_database))
            state.migrations = migrations
            state.fingerprint = fingerprint
        return list(state.migrations)
