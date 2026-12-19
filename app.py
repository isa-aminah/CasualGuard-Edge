
"""CAUSALGUARD-EDGE multipage application entrypoint."""

import streamlit as st

from navigation import render_sidebar
from style import apply_theme
from app.mqtt_manager import MQTTManager
from app.request_cache import begin_application_request
from app.database_lifecycle import initialize_database_once_per_configuration
from video_library import VideoLibraryError


# --------------------------------------------------
# SHARED MQTT CONNECTION
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_mqtt_manager():
    """Create one shared MQTT manager for the application."""
    manager = MQTTManager()
    manager.start()
    return manager


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CAUSALGUARD-EDGE",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

begin_application_request()

try:
    initialize_database_once_per_configuration()
except VideoLibraryError as exc:
    st.error(f"PostgreSQL is required to start CAUSALGUARD-EDGE. {exc}")
    st.stop()

apply_theme()


# --------------------------------------------------
# INITIALIZE MQTT
# --------------------------------------------------

mqtt_manager = get_mqtt_manager()

# Make the manager accessible to all application pages.
st.session_state["mqtt_manager"] = mqtt_manager


# --------------------------------------------------
# APPLICATION NAVIGATION
# --------------------------------------------------

pages = {
    "Dashboard": st.Page(
        "app/dashboard.py",
        title="Dashboard",
        default=True,
    ),
    "Video Analysis": st.Page(
        "app/pages/2_Video_Analysis.py",
        title="Video Analysis",
    ),
    "Causal Analysis": st.Page(
        "app/pages/3_Causal_Analysis.py",
        title="Causal Analysis",
    ),
    "Counterfactual Analysis": st.Page(
        "app/pages/4_Counterfactual_Analysis.py",
        title="Counterfactual Analysis",
    ),
    "Alert Status": st.Page(
        "app/pages/6_Alert_Settings.py",
        title="Alert Status",
    ),
}

navigation = st.navigation(
    list(pages.values()),
    position="hidden",
)

render_sidebar(pages)

navigation.run()
