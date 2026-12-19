"""Session-state helpers shared by pages that inspect a video event."""

from __future__ import annotations

import streamlit as st


DEFAULT_EVENT_ID = "E003"
DEFAULT_TIMESTAMP = 12.4


def initialize() -> None:
    """Set predictable defaults without overwriting a user's current selection."""
    st.session_state.setdefault("active_event_id", None)
    st.session_state.setdefault("active_interaction_id", None)
    st.session_state.setdefault("active_video_timestamp", DEFAULT_TIMESTAMP)
    st.session_state.setdefault("active_video_id", None)
    st.session_state.setdefault("active_episode_id", None)


def set_active_event(
    event_id: str | None,
    interaction_id: str | None = None,
) -> None:
    initialize()
    if st.session_state.get("active_event_id") != event_id:
        st.session_state["active_episode_id"] = None
    st.session_state["active_event_id"] = event_id
    st.session_state["active_interaction_id"] = interaction_id


def get_active_event() -> str | None:
    initialize()
    value = st.session_state.get("active_event_id")
    return str(value) if value is not None else None


def get_active_interaction() -> str | None:
    initialize()
    value = st.session_state.get("active_interaction_id")
    return str(value) if value is not None else None


def event_selector_widget_key(video_id: str | None, page_id: str) -> str:
    return f"selected_event_{page_id}_{video_id or 'none'}"


def select_event_for_video(
    event_id: str,
    video_id: str | None,
    interaction_id: str | None = None,
    page_id: str = "video_analysis",
) -> None:
    """Set an explicit event choice before its keyed selector is rendered."""
    set_active_event(event_id, interaction_id)
    st.session_state[event_selector_widget_key(video_id, page_id)] = event_id


def set_timestamp(timestamp: float) -> None:
    st.session_state["active_video_timestamp"] = max(0.0, float(timestamp))


def get_timestamp() -> float:
    initialize()
    return float(st.session_state["active_video_timestamp"])


def set_active_video(video_id: str | None) -> None:
    initialize()
    if st.session_state.get("active_video_id") != video_id:
        st.session_state["active_event_id"] = None
        st.session_state["active_interaction_id"] = None
        st.session_state["active_episode_id"] = None
    st.session_state["active_video_id"] = video_id


def get_active_video() -> str | None:
    initialize()
    return st.session_state.get("active_video_id")


def set_active_episode(episode_id: str | None) -> None:
    initialize()
    st.session_state["active_episode_id"] = episode_id


def get_active_episode() -> str | None:
    initialize()
    value = st.session_state.get("active_episode_id")
    return str(value) if value is not None else None
