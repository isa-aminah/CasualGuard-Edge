"""Data reused only for the lifetime of one Streamlit script run."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from typing import TypeVar

import streamlit as st

T = TypeVar("T")

_REQUEST_CACHE_KEY = "_causalguard_request_data"
_PAGE_PENDING_KEY = "_causalguard_request_page_pending"


def _state(state: MutableMapping | None = None) -> MutableMapping:
    return state if state is not None else st.session_state


def begin_application_request(state: MutableMapping | None = None) -> None:
    """Start a fresh run before the shared sidebar is rendered."""
    session = _state(state)
    session[_REQUEST_CACHE_KEY] = {}
    session[_PAGE_PENDING_KEY] = True


def begin_page_request(state: MutableMapping | None = None) -> None:
    """Reset direct page runs while retaining data loaded by the shared sidebar."""
    session = _state(state)
    if session.pop(_PAGE_PENDING_KEY, False):
        return
    session[_REQUEST_CACHE_KEY] = {}


def request_cached(
    key: object,
    loader: Callable[[], T],
    state: MutableMapping | None = None,
) -> T:
    session = _state(state)
    cache = session.get(_REQUEST_CACHE_KEY)
    if not isinstance(cache, dict):
        cache = {}
        session[_REQUEST_CACHE_KEY] = cache
    if key not in cache:
        cache[key] = loader()
    return cache[key]


def list_videos_for_request(
    state: MutableMapping | None = None,
) -> list[dict]:
    from video_library import list_videos

    return request_cached("saved_videos", list_videos, state)


def get_video_for_request(
    video_id: str | None,
    state: MutableMapping | None = None,
) -> dict | None:
    if not video_id:
        return None
    from video_library import get_video

    return request_cached(
        ("saved_video", str(video_id)),
        lambda: get_video(video_id),
        state,
    )
