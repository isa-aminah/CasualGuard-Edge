"""Upload, save, review, and run YOLO + ByteTrack on video clips."""
import uuid

from html import escape

import streamlit as st

from active_video import (
    get_active_event,
    get_active_video,
    select_event_for_video,
    set_active_video,
)
from app.components import (
    episode_assessment_explorer,
    event_selector,
    event_label,
    html_table,
    metric_table,
)
from app.video_processing import MODEL_WEIGHTS, analyze_video
from app.performance import file_size_bytes, measure_call, measure_page
from app.analysis_sessions import AnalysisSessionHeartbeat
from app.request_cache import (
    begin_page_request,
    get_video_for_request,
    list_videos_for_request,
)
from app.video_views import render_video_pair
from navigation import page_header
from video_library import (
    MAX_VIDEO_BYTES,
    VideoLibraryError,
    analysis_is_current,
    delete_video,
    get_mqtt_delivery,
    claim_mqtt_delivery,
    record_live_observation,
    record_mqtt_delivery,
    record_analysis,
    start_video_analysis_session,
    interrupt_video_analysis_session,
    save_video,
    source_path,
    videos_directory,
)

@measure_page("page.video_analysis")
def render() -> None:
    begin_page_request()
    page_header("Video Analysis", "Save clips for later, then detect pedestrians and track vehicles with YOLO + ByteTrack")

    with st.container(border=True):
        st.markdown("<div class='cg-title'>Video Library</div>", unsafe_allow_html=True)
        upload_col, save_col = st.columns([3, 1], vertical_alignment="bottom")
        with upload_col:
            uploaded = st.file_uploader(
                "Upload a video to the server library",
                type=["mp4", "mov", "avi", "mkv", "webm"],
                key="video_upload",
                help="Videos are saved on the application server and remain available in this library.",
            )
        with save_col:
            save_clicked = st.button(
                "Save video",
                type="primary",
                disabled=uploaded is None,
                use_container_width=True,
            )

        if save_clicked and uploaded is not None:
            if uploaded.size > MAX_VIDEO_BYTES:
                st.error("The video exceeds the 500 MB limit.")
            else:
                try:
                    video = save_video(uploaded.getvalue(), uploaded.name)
                    set_active_video(video["video_id"])
                    st.session_state["pending_shared_video_selection"] = video["video_id"]
                    st.success(f"Saved **{video['original_name']}** to the server video library.")
                    st.rerun()
                except VideoLibraryError as exc:
                    st.error(str(exc))
                except OSError as exc:
                    st.error(f"Could not save the video to server storage: {exc}")

        saved_videos = list_videos_for_request()
        st.caption(f"{len(saved_videos)} video(s) saved in the server library.")
        if saved_videos:
            active_video_id = get_active_video()
            video_ids = [video["video_id"] for video in saved_videos]
            selected_index = (
                video_ids.index(active_video_id)
                if active_video_id in video_ids
                else 0
            )
            selection_key = f"video_library_selection_{active_video_id or 'none'}"
            selected_library_id = st.selectbox(
                "Choose a saved video to use",
                options=video_ids,
                index=selected_index,
                format_func=lambda video_id: next(
                    video["original_name"]
                    for video in saved_videos
                    if video["video_id"] == video_id
                ),
                key=selection_key,
                help="Loading a saved clip makes it active across the dashboard, causal analysis, and other pages.",
            )

            with st.expander(
                "Saved video library",
                expanded=False,
                key="saved_video_library_expander",
                on_change="rerun",
            ) as library_section:
                if library_section.open:
                    rows = [
                        [
                            escape(video["original_name"]),
                            escape(video["uploaded_at"][:19].replace("T", " ") + " UTC"),
                            f"{video['size_bytes'] / (1024 * 1024):.1f} MB",
                            "Analyzed" if video["processed_filename"] else "Not analyzed",
                        ]
                        for video in saved_videos
                    ]
                    st.markdown(
                        html_table(["Video", "Saved", "Size", "Analysis"], rows),
                        unsafe_allow_html=True,
                    )

        selected_video_id = get_active_video()
        selected_video = get_video_for_request(selected_video_id)
        if selected_video is None:
            st.info("Upload and save a clip here. Saved videos can then be selected from the shared sidebar menu.")
        else:
            st.caption(
                f"Selected: **{selected_video['original_name']}** · "
                f"saved {selected_video['uploaded_at'][:19].replace('T', ' ')} UTC"
            )
            with st.expander("Delete saved video"):
                st.warning(
                    "Deleting permanently removes this original clip, its annotated video, "
                    "and all saved analysis for this video."
                )
                confirmed = st.checkbox(
                    f"I understand this permanently deletes {selected_video['original_name']}.",
                    key=f"confirm_delete_{selected_video_id}",
                )
                delete_clicked = st.button(
                    "Delete video and analysis",
                    disabled=not confirmed,
                    key=f"delete_video_{selected_video_id}",
                    use_container_width=True,
                )
                if delete_clicked:
                    try:
                        delete_video(selected_video_id)
                        set_active_video(None)
                        st.session_state.pop("active_event_id", None)
                        st.session_state.pop("video_library_selection", None)
                        st.session_state.pop(
                            f"video_library_selection_{selected_video_id}", None
                        )
                        st.success(
                            f"Deleted **{selected_video['original_name']}** and its saved analysis."
                        )
                        st.rerun()
                    except VideoLibraryError as exc:
                        st.error(str(exc))
                    except OSError as exc:
                        st.error(f"Could not delete the saved video files: {exc}")

    event_id, event = event_selector("video_analysis")
    video_col, details_col = st.columns([2.15, .95], gap="large")
    with video_col:
        with st.container(border=True):
            if selected_video:
                has_analysis = analysis_is_current(selected_video, MODEL_WEIGHTS)
                render_video_pair(selected_video)

                if has_analysis:
                    st.success(
                        f"Tracked with **{selected_video['model_name']}** and ByteTrack · "
                        f"{selected_video['frames_processed']:,} frames"
                    )
                    count_cols = st.columns(4)
                    count_cols[0].metric("Pedestrian tracks", selected_video["pedestrian_tracks"])
                    count_cols[1].metric("Vehicle tracks", selected_video["vehicle_tracks"])
                    count_cols[2].metric("Person detections", selected_video["pedestrian_detections"])
                    count_cols[3].metric("Vehicle detections", selected_video["vehicle_detections"])
                else:
                    st.caption(
                        "Detections are filtered to people, cars, motorcycles, buses, and trucks. "
                        "Each annotated frame includes ByteTrack IDs."
                    )

                analyze_clicked = st.button(
                    "Run YOLO + ByteTrack",
                    type="primary",
                    use_container_width=True,
                    key=f"analyze_{selected_video_id}",
                )
                if analyze_clicked:
                    progress = st.progress(0, text="Preparing video analysis…")
                    live_alert_area = st.empty()
                    live_warning_count = {"value": 0}
                    analysis_session_id = start_video_analysis_session(selected_video_id)
                    session_heartbeat = AnalysisSessionHeartbeat(analysis_session_id)


                    def show_live_warning(warning: dict) -> None:
                        live_warning_count["value"] += 1
                        record_live_observation(
                            selected_video_id, warning, analysis_session_id
                        )
                        ttc = warning.get("ttc")
                        ttc_display = f"{ttc:.2f}s" if ttc is not None else "unavailable"

                        # Get the shared MQTT manager
                        mqtt_manager = st.session_state.get("mqtt_manager")

                        # Generate a unique alert ID
                        interaction_key = warning["interaction_id"]
                        episode_id = warning["episode_id"]

                        # Generate a unique ID for every individual MQTT alert.
                        event_id = uuid.uuid4().hex
                        risk_level = str(warning["risk_level"]).upper()

                        # Keep SAFE compatible with the database risk-level values.
                        if risk_level == "SAFE":
                            risk_level = "LOW"

                        mqtt_message = "MQTT: Not sent"

                        # Send the warning to the ESP32
                        if mqtt_manager is not None:
                            try:
                                claimed = claim_mqtt_delivery(
                                    selected_video_id,
                                    event_id,
                                    risk_level,
                                    interaction_id=interaction_key,
                                    episode_id=episode_id,
                                )
                                if claimed:
                                    queued = mqtt_manager.enqueue_alert({
                                        "event_id": event_id,
                                        "video_id": selected_video_id,
                                        "interaction_id": interaction_key,
                                        "episode_id": episode_id,
                                        "risk_level": risk_level,
                                        "risk_score": warning["risk_score"],
                                        "source": f"video:{selected_video_id}",
                                        "t_cpa": warning.get("t_cpa"),
                                        "d_cpa": warning["d_cpa"],
                                    })
                                    if queued:
                                        mqtt_message = (
                                            "MQTT: Queued; broker acknowledgement pending "
                                            "(device receipt unconfirmed)"
                                        )
                                    else:
                                        record_mqtt_delivery(
                                        selected_video_id,
                                        event_id,
                                        risk_level,
                                        "FAILED",
                                        interaction_id=interaction_key,
                                        episode_id=episode_id,
                                        last_error="MQTT alert queue is full or stopping.",
                                    )
                                        mqtt_message = "MQTT: Queue unavailable; retry on analysis rerun"
                                else:
                                    delivery = get_mqtt_delivery(selected_video_id, event_id)
                                    status = delivery["delivery_status"] if delivery else "UNKNOWN"
                                    if status == "PUBLISHED":
                                        mqtt_message = "MQTT: Broker acknowledged; device receipt unconfirmed"
                                    elif status == "FAILED":
                                        mqtt_message = "MQTT: Previous delivery failed; retry on analysis rerun"
                                    else:
                                        mqtt_message = "MQTT: Duplicate queued alert suppressed"
                            except Exception as exc:
                                mqtt_message = f"MQTT error: {exc}"
                        else:
                            mqtt_message = "MQTT manager unavailable"

                        # Display warning on dashboard
                        live_alert_area.warning(
                            f"PATH A WARNING #{live_warning_count['value']} | "
                            f"{warning['risk_level']} risk | "
                            f"Pedestrian {warning['pedestrian_track_id']} - "
                            f"Vehicle {warning['vehicle_track_id']} | "
                            f"Risk score: {warning['risk_score']:.2f} | "
                            f"TTC: {ttc_display} | "
                            f"CPA distance: {warning['d_cpa']:.2f} px\n\n"
                            f"**{mqtt_message}**"
                        )


                    try:
                        print("[DIAG] Analysis started", flush=True)
                        result = analyze_video(
                            source_path(selected_video),
                            selected_video_id,
                            progress_callback=lambda value, text: progress.progress(value, text=text),
                            alert_callback=show_live_warning,
                            analysis_session_id=analysis_session_id,
                            session_progress_callback=session_heartbeat.submit,
                        )
                        print("[DIAG] analyze_video returned", flush=True)
                        session_heartbeat.stop()
                        print("[DIAG] Heartbeat stopped", flush=True)
                        from time import perf_counter

                        trajectory_count = sum(
                            len(event.get("pedestrian_path") or [])
                            + len(event.get("vehicle_path") or [])
                            for event in (result.get("events") or [])
                        )
                        print(
                            f"[DIAG] Saving analysis: {trajectory_count} trajectory rows",
                            flush=True,
                        )
                        save_started = perf_counter()
                        record_analysis(selected_video_id, result)
                        print(
                            f"[DIAG] Analysis saved successfully in "
                            f"{perf_counter() - save_started:.2f} seconds",
                            flush=True,
                        )
                        st.success("Detection and tracking finished. The annotated video is saved in your library.")
                        st.rerun()
                    except (ImportError, ModuleNotFoundError) as exc:
                        session_heartbeat.stop()
                        interrupt_video_analysis_session(
                            analysis_session_id, type(exc).__name__
                        )
                        st.error(
                            "YOLO video dependencies are not installed. Install the project requirements "
                            "with `python -m pip install -r requirements.txt`, then restart Streamlit."
                        )
                        st.exception(exc)
                    except Exception as exc:
                        session_heartbeat.stop()
                        interrupt_video_analysis_session(
                            analysis_session_id, type(exc).__name__
                        )
                        print("[DIAG] Failure type:", type(exc).__name__, flush=True)
                        st.error(f"Video analysis failed: {exc}")
                        st.caption("Check that the source clip is readable, the model weights are available, and the server can write to its data directory.")
            else:
                st.info("Upload and save a video to run person and vehicle detection with YOLO + ByteTrack.")


    with details_col:
        with st.container(border=True):
            st.markdown(
                f"<div class='cg-title'>Event Details · {event_id or '—'}</div>",
                unsafe_allow_html=True,
            )

            if event:
                snapshot_filename = event.get("snapshot_filename")

                if snapshot_filename:
                    snapshot_path = videos_directory() / snapshot_filename

                    if snapshot_path.is_file():
                        measure_call(
                            "media.event_snapshot",
                            lambda: st.image(
                                str(snapshot_path),
                                caption=(
                                    f"Closest-approach snapshot · "
                                    f"{event.get('time', 'N/A')} seconds"
                                ),
                                use_container_width=True,
                            ),
                            payload_size_bytes=file_size_bytes(snapshot_path),
                        )
                    else:
                        st.warning("Event snapshot file was not found.")
                else:
                    st.info("No snapshot is available for this event.")

                st.markdown(
                    f"**Interaction:** {event.get('interaction', 'N/A')}"
                )

                st.markdown(
                    f"**Risk level:** {event.get('risk_level', 'N/A').upper()}"
                )

                st.markdown(
                    f"**Risk score:** {event.get('risk_score', 'N/A')}"
                )

                st.markdown(
                    metric_table(event, include_location=True),
                    unsafe_allow_html=True,
                )

            elif selected_video and analysis_is_current(selected_video, MODEL_WEIGHTS):
                st.info(
                    "No pedestrian-vehicle interactions met the "
                    "close-approach threshold for this video."
                )
            elif selected_video:
                st.info(
                    "Run YOLO + ByteTrack to calculate event metrics "
                    "from the selected video."
                )
            else:
                st.info(
                    "Event metrics appear here after a saved video is analyzed."
                )

            if selected_video and selected_video["processed_at"]:
                st.caption(
                    f"Last processed: "
                    f"{selected_video['processed_at'][:19].replace('T', ' ')} UTC"
                )

    # Event Explorer
    st.divider()
    st.markdown("## Interaction Event Explorer")
    st.caption(
        "Browse every detected pedestrian–vehicle interaction "
        "and select an event for detailed analysis."
    )

    explorer_page_key = f"interaction_explorer_page_{selected_video_id or 'none'}"
    explorer_filter_key = f"interaction_explorer_filters_{selected_video_id or 'none'}"
    previous_video_id = st.session_state.get("interaction_explorer_video_id")
    if previous_video_id != selected_video_id:
        st.session_state[explorer_page_key] = 1
        st.session_state["interaction_explorer_video_id"] = selected_video_id

    if selected_video and analysis_is_current(selected_video, MODEL_WEIGHTS):
        saved_events = selected_video.get("analysis", {}).get("events", [])

        if saved_events:
            filter_col, search_col, sort_col = st.columns([1, 2, 1])

            with filter_col:
                risk_filter = st.selectbox(
                    "Risk level",
                    ["All", "High", "Medium", "Low"],
                    key=f"event_risk_filter_{selected_video_id}",
                )

            with search_col:
                event_search = st.text_input(
                    "Search event or track ID",
                    placeholder="e.g. A46AE5-001 or P43",
                    key=f"event_search_{selected_video_id}",
                )

            with sort_col:
                sort_order = st.selectbox(
                    "Sort events",
                    ["Highest risk", "Earliest first", "Latest first"],
                    key=f"event_sort_{selected_video_id}",
                )

            filtered_events = []

            for saved_event in saved_events:
                level = str(saved_event.get("risk_level", "")).lower()

                if risk_filter != "All" and level != risk_filter.lower():
                    continue

                searchable = " ".join([
                    str(saved_event.get("event_id", "")),
                    str(saved_event.get("interaction", "")),
                    str(saved_event.get("pedestrian_track_id", "")),
                    str(saved_event.get("vehicle_track_id", "")),
                ]).lower()

                if event_search.lower() not in searchable:
                    continue

                filtered_events.append(saved_event)

            if sort_order == "Highest risk":
                filtered_events.sort(
                    key=lambda e: e.get("risk_score", 0),
                    reverse=True,
                )
            elif sort_order == "Earliest first":
                filtered_events.sort(
                    key=lambda e: e.get("time_seconds", 0)
                )
            else:
                filtered_events.sort(
                    key=lambda e: e.get("time_seconds", 0),
                    reverse=True,
                )

            filter_signature = (risk_filter, event_search, sort_order)
            if st.session_state.get(explorer_filter_key) != filter_signature:
                st.session_state[explorer_filter_key] = filter_signature
                st.session_state[explorer_page_key] = 1

            high_count = sum(
                str(e.get("risk_level", "")).lower() == "high"
                for e in saved_events
            )
            medium_count = sum(
                str(e.get("risk_level", "")).lower() == "medium"
                for e in saved_events
            )

            metric_cols = st.columns(3)
            metric_cols[0].metric("Total events", len(saved_events))
            metric_cols[1].metric("High risk", high_count)
            metric_cols[2].metric("Medium risk", medium_count)

            total_pages = max(1, (len(filtered_events) + 9) // 10)
            current_page = st.session_state.get(explorer_page_key, 1)
            current_page = min(max(current_page, 1), total_pages)
            st.session_state[explorer_page_key] = current_page
            current_page = st.selectbox(
                "Event page",
                options=list(range(1, total_pages + 1)),
                format_func=lambda page: f"Page {page} of {total_pages}",
                key=explorer_page_key,
            )
            page_start = (current_page - 1) * 10
            page_events = filtered_events[page_start:page_start + 10]
            shown_range = (
                f"showing {page_start + 1}–{page_start + len(page_events)}"
                if page_events
                else "showing no events"
            )
            st.caption(
                f"Page {current_page} of {total_pages} · "
                f"{len(filtered_events)} matching events · {shown_range}"
            )

            if not filtered_events:
                st.info("No events match the selected filters.")
            else:
                for saved_event in page_events:
                    event_key = saved_event["event_id"]
                    snapshot_filename = saved_event.get("snapshot_filename")
                    snapshot_path = (
                        videos_directory() / snapshot_filename
                        if snapshot_filename else None
                    )

                    with st.container(border=True):
                        image_col, info_col, action_col = st.columns(
                            [1.2, 2, 1],
                            vertical_alignment="center",
                        )

                        with image_col:
                            if snapshot_path and snapshot_path.is_file():
                                measure_call(
                                    "media.event_thumbnail",
                                    lambda: st.image(
                                        str(snapshot_path),
                                        use_container_width=True,
                                    ),
                                    payload_size_bytes=file_size_bytes(snapshot_path),
                                )
                            else:
                                st.caption("Snapshot unavailable")

                        with info_col:
                            level = str(
                                saved_event.get("risk_level", "Unknown")
                            ).upper()

                            if event_key == get_active_event():
                                st.markdown(
                                    "<span style='color:#2dd4bf;font-weight:700'>"
                                    "SELECTED EVENT</span>",
                                    unsafe_allow_html=True,
                                )
                            st.markdown(f"**{event_key} · {level}**")
                            st.write(
                                saved_event.get("interaction", "Unknown interaction")
                            )
                            st.write(
                                f"Timestamp: {saved_event.get('time', 'N/A')} s"
                            )
                            st.write(
                                f"Risk score: "
                                f"{saved_event.get('risk_score', 0):.3f}"
                            )


                        with action_col:
                            st.button(
                                "Inspect event",
                                key=f"inspect_{selected_video_id}_{event_key}",
                                use_container_width=True,
                                on_click=select_event_for_video,
                                args=(
                                    event_key,
                                    selected_video_id,
                                    saved_event.get("interaction_id"),
                                    "video_analysis",
                                ),
                            )

        else:
            st.info("No interaction events are available for this video.")
    else:
        st.info("Analyze a video to populate the Event Explorer.")

    episode_assessment_explorer(
        selected_video_id if selected_video is not None else None
    )

if __name__ == "__main__":
    render()
