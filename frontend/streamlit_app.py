
import streamlit as st
import cv2
import uuid
import pandas as pd

from pathlib import Path

from app.vision.detector import VisionDetector
from app.vision.video_processor import VideoProcessor


# =================================================
# PAGE CONFIGURATION
# =================================================

st.set_page_config(
    page_title="AI Vision Intelligence",
    page_icon="👁️",
    layout="wide"
)

st.title("AI Vision Intelligence Platform")

st.caption(
    "Computer Vision | OpenCV | YOLO | ByteTrack | "
    "Zone Intelligence | Intrusion Detection | "
    "Movement Heatmap Analytics"
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =================================================
# LOAD MODELS
# =================================================

@st.cache_resource
def load_detector():
    return VisionDetector()


@st.cache_resource
def load_video_processor():
    return VideoProcessor()


# =================================================
# SESSION STATE
# =================================================

if "tracking_result" not in st.session_state:
    st.session_state["tracking_result"] = None


# =================================================
# SIDEBAR CONFIGURATION
# =================================================

st.sidebar.title("Configuration")

confidence = st.sidebar.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=0.95,
    value=0.35,
    step=0.05
)

frame_skip = st.sidebar.selectbox(
    "Tracking Frame Interval",
    options=[1, 2, 3, 5],
    index=2,
    format_func=lambda x: f"Every {x} frames"
)

st.sidebar.info(
    "For CPU processing, start with every 3 or 5 frames."
)

st.sidebar.divider()

st.sidebar.subheader("Platform Modules")

st.sidebar.write("✅ Image Intelligence")
st.sidebar.write("✅ Video Object Tracking")
st.sidebar.write("✅ ByteTrack Object IDs")
st.sidebar.write("✅ Zone Intelligence")
st.sidebar.write("✅ Intrusion Detection")
st.sidebar.write("✅ Movement Heatmap Analytics")
st.sidebar.write("✅ Analytics and CSV Reports")


# =================================================
# APPLICATION TABS
# =================================================

image_tab, video_tab, analytics_tab = st.tabs([
    "Image Intelligence",
    "Video Intelligence",
    "Tracking Analytics"
])


# =================================================
# IMAGE INTELLIGENCE
# =================================================

with image_tab:

    st.header("Image Object Detection")

    uploaded_image = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_image:

        image_bytes = uploaded_image.getvalue()

        st.image(
            image_bytes,
            caption="Original Image",
            width="stretch"
        )

        if st.button(
            "Analyze Image",
            key="analyze_image",
            type="primary"
        ):

            with st.spinner("Detecting objects..."):

                try:

                    detector = load_detector()

                    result = detector.detect_image(
                        image_bytes,
                        confidence
                    )

                    annotated = cv2.cvtColor(
                        result["annotated_image"],
                        cv2.COLOR_BGR2RGB
                    )

                    col1, col2 = st.columns(2)

                    with col1:

                        st.subheader("Detection Results")

                        st.image(
                            annotated,
                            width="stretch"
                        )

                    with col2:

                        st.subheader("Detection Statistics")

                        st.metric(
                            "Total Objects",
                            result["total_objects"]
                        )

                        st.dataframe(
                            result["detections"],
                            use_container_width=True
                        )

                except Exception as error:

                    st.error(
                        f"Image detection failed: {error}"
                    )


# =================================================
# VIDEO INTELLIGENCE
# =================================================

with video_tab:

    st.header("YOLO + ByteTrack Video Tracking")

    st.write(
        "Upload a video to detect, track and monitor "
        "objects inside configured zones."
    )

    uploaded_video = st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov"],
        key="video_upload"
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button(
            "Start Object Tracking",
            type="primary"
        ):

            video_id = uuid.uuid4().hex

            input_path = (
                OUTPUT_DIR / f"input_{video_id}.mp4"
            )

            output_path = (
                OUTPUT_DIR / f"tracked_{video_id}.mp4"
            )

            input_path.write_bytes(
                uploaded_video.getvalue()
            )

            try:

                processor = load_video_processor()

                with st.spinner(
                    "YOLO + ByteTrack + Zone Intelligence "
                    "are processing your video..."
                ):

                    result = processor.process_video(
                        input_path=input_path,
                        output_path=output_path,
                        confidence=confidence,
                        frame_skip=frame_skip,
                        imgsz=416
                    )

                st.session_state["tracking_result"] = result

                st.success(
                    "Video tracking and zone analysis completed!"
                )

                # -------------------------------------
                # TRACKING PERFORMANCE
                # -------------------------------------

                st.subheader("Tracking Performance")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Total Frames",
                    result.get("total_frames", 0)
                )

                c2.metric(
                    "Processed Frames",
                    result.get("processed_frames", 0)
                )

                c3.metric(
                    "Detection Events",
                    result.get("total_detections", 0)
                )

                # -------------------------------------
                # UNIQUE OBJECT STATISTICS
                # -------------------------------------

                st.subheader("Unique Object Statistics")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Unique People",
                    result.get("unique_people", 0)
                )

                c2.metric(
                    "Unique Vehicles",
                    result.get("unique_vehicles", 0)
                )

                c3.metric(
                    "Total Unique Objects",
                    result.get("total_unique_objects", 0)
                )

                # -------------------------------------
                # ENTRY / EXIT ANALYTICS
                # -------------------------------------

                st.subheader("Entry / Exit Analytics")

                c1, c2 = st.columns(2)

                c1.metric(
                    "Entry Events",
                    result.get("entry_count", 0)
                )

                c2.metric(
                    "Exit Events",
                    result.get("exit_count", 0)
                )

                # -------------------------------------
                # ZONE INTELLIGENCE SUMMARY
                # -------------------------------------

                st.subheader("Zone Intelligence Summary")

                zone_events = result.get("zone_events", [])

                intrusion_count = result.get(
                    "zone_intrusion_count",
                    sum(
                        1 for event in zone_events
                        if event.get("event_type") == "ENTER"
                    )
                )

                zone_event_count = result.get(
                    "zone_event_count",
                    len(zone_events)
                )

                zone_counts = result.get("zone_counts", {})

                active_zone_objects = sum(
                    zone_counts.values()
                ) if zone_counts else 0

                z1, z2, z3 = st.columns(3)

                z1.metric(
                    "Intrusion Events",
                    intrusion_count
                )

                z2.metric(
                    "Total Zone Events",
                    zone_event_count
                )

                z3.metric(
                    "Objects Currently in Zones",
                    active_zone_objects
                )

                # -------------------------------------
                # PROCESSED VIDEO
                # -------------------------------------

                st.subheader("Processed Tracking Video")

                if output_path.exists():

                    st.video(str(output_path))

                    st.download_button(
                        "Download Tracked Video",
                        data=output_path.read_bytes(),
                        file_name="tracked_video.mp4",
                        mime="video/mp4"
                    )

                else:

                    st.warning(
                        "Processed video file was not found."
                    )

                # -------------------------------------
                # TRACKING CSV
                # -------------------------------------

                csv_path = result.get("csv_path")

                if csv_path:

                    csv_path = Path(csv_path)

                    if csv_path.exists():

                        st.download_button(
                            "Download Tracking CSV",
                            data=csv_path.read_bytes(),
                            file_name="tracking_results.csv",
                            mime="text/csv"
                        )

                # -------------------------------------
                # ZONE EVENT CSV
                # -------------------------------------

                zone_csv_path = result.get(
                    "zone_event_csv_path"
                )

                if zone_csv_path:

                    zone_csv_path = Path(zone_csv_path)

                    if zone_csv_path.exists():

                        st.download_button(
                            "Download Zone Event CSV",
                            data=zone_csv_path.read_bytes(),
                            file_name="zone_events.csv",
                            mime="text/csv"
                        )

                st.info(
                    "ByteTrack IDs are video-local. They may change "
                    "if an object is lost and reacquired."
                )

            except Exception as error:

                st.error(
                    f"Video tracking failed: {error}"
                )

            finally:

                input_path.unlink(missing_ok=True)


# =================================================
# TRACKING ANALYTICS
# =================================================

with analytics_tab:

    st.header("Object Tracking Analytics")

    result = st.session_state.get("tracking_result")

    if result is None:

        st.info(
            "Upload and process a video in the "
            "Video Intelligence tab to view analytics."
        )

    else:

        # =============================================
        # SECTION 1: UNIQUE OBJECT COUNTS
        # =============================================

        st.subheader("Unique Object Counts")

        class_counts = result.get("class_counts", {})

        if class_counts:

            counts_df = pd.DataFrame(
                list(class_counts.items()),
                columns=["Object", "Unique Count"]
            )

            st.bar_chart(
                counts_df.set_index("Object")
            )

        else:

            st.warning(
                "No tracked objects were found."
            )

        # =============================================
        # SECTION 2: TRACKING RECORDS
        # =============================================

        st.subheader("Tracking Records")

        records = result.get("tracking_records", [])

        if records:

            tracking_df = pd.DataFrame(records)

            st.dataframe(
                tracking_df,
                use_container_width=True
            )

            st.download_button(
                "Export Tracking Analytics CSV",
                data=tracking_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="tracking_analytics.csv",
                mime="text/csv"
            )

        else:

            st.info(
                "No tracking records available."
            )

        # =============================================
        # SECTION 3: PROCESSING PERFORMANCE
        # =============================================

        st.subheader("Processing Performance")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Processing Time",
            f"{result.get('processing_time', 0)} sec"
        )

        col2.metric(
            "Processing FPS",
            result.get("processing_fps", 0)
        )

        col3.metric(
            "Video FPS",
            result.get("fps", 0)
        )

        # =============================================
        # SECTION 4: ENTRY / EXIT ANALYTICS
        # =============================================

        st.divider()

        st.subheader("Entry / Exit Analytics")

        col1, col2 = st.columns(2)

        col1.metric(
            "Entry Events",
            result.get("entry_count", 0)
        )

        col2.metric(
            "Exit Events",
            result.get("exit_count", 0)
        )

        st.write(
            "Entry IDs:",
            result.get("entry_ids", [])
        )

        st.write(
            "Exit IDs:",
            result.get("exit_ids", [])
        )

        # =============================================
        # SECTION 5: AI ZONE INTELLIGENCE
        # =============================================

        st.divider()

        st.header("AI Zone Intelligence")

        st.caption(
            "Restricted-area monitoring and object intrusion analytics"
        )

        zone_events = result.get("zone_events", [])

        zone_counts = result.get("zone_counts", {})

        intrusion_count = result.get(
            "zone_intrusion_count",
            sum(
                1 for event in zone_events
                if event.get("event_type") == "ENTER"
            )
        )

        zone_event_count = result.get(
            "zone_event_count",
            len(zone_events)
        )

        active_zone_objects = sum(
            zone_counts.values()
        ) if zone_counts else 0

        z1, z2, z3 = st.columns(3)

        z1.metric(
            "Total Intrusions",
            intrusion_count
        )

        z2.metric(
            "Total Zone Events",
            zone_event_count
        )

        z3.metric(
            "Active Zone Objects",
            active_zone_objects
        )

        # ---------------------------------------------
        # CONFIGURED ZONES
        # ---------------------------------------------

        st.subheader("Configured Restricted Zones")

        zones = result.get("zones", {})

        if zones:

            for zone_name, polygon in zones.items():

                with st.expander(zone_name):

                    st.write(
                        "Zone polygon coordinates:"
                    )

                    st.write(polygon)

        else:

            st.info(
                "No zone configuration was returned."
            )

        # ---------------------------------------------
        # OBJECTS INSIDE ZONES
        # ---------------------------------------------

        st.subheader("Objects Currently Inside Zones")

        if zone_counts:

            zone_count_df = pd.DataFrame(
                list(zone_counts.items()),
                columns=["Zone", "Active Objects"]
            )

            st.bar_chart(
                zone_count_df.set_index("Zone")
            )

        else:

            st.info(
                "No active objects inside configured zones."
            )

        # ---------------------------------------------
        # ZONE EVENT HISTORY
        # ---------------------------------------------

        st.subheader("Zone Event History")

        if zone_events:

            event_df = pd.DataFrame(zone_events)

            preferred_columns = [
                "track_id",
                "class_name",
                "zone",
                "event",
                "event_type",
                "timestamp_seconds",
                "dwell_time_seconds"
            ]

            available_columns = [
                column
                for column in preferred_columns
                if column in event_df.columns
            ]

            event_df = event_df[available_columns]

            st.dataframe(
                event_df,
                use_container_width=True
            )

            # -----------------------------------------
            # INTRUSION BY OBJECT CLASS
            # -----------------------------------------

            st.subheader("Intrusions by Object Class")

            if (
                "event_type" in event_df.columns
                and "class_name" in event_df.columns
            ):

                enter_events = event_df[
                    event_df["event_type"] == "ENTER"
                ]

                class_event_counts = (
                    enter_events["class_name"]
                    .value_counts()
                )

                if not class_event_counts.empty:

                    st.bar_chart(class_event_counts)

                else:

                    st.info(
                        "No ENTER events available for this video."
                    )

            # -----------------------------------------
            # EVENT TYPE SUMMARY
            # -----------------------------------------

            st.subheader("Zone Event Type Summary")

            if "event_type" in event_df.columns:

                event_type_counts = (
                    event_df["event_type"]
                    .value_counts()
                )

                st.bar_chart(event_type_counts)

            # -----------------------------------------
            # DOWNLOAD ZONE REPORT
            # -----------------------------------------

            st.download_button(
                "Download Complete Zone Intelligence Report",
                data=event_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="zone_intelligence_report.csv",
                mime="text/csv"
            )

        else:

            st.success(
                "No zone intrusion events detected in this video."
            )

        # =============================================
        # SECTION 6: MOVEMENT HEATMAP ANALYTICS
        # =============================================

        st.divider()

        st.header("Movement Heatmap Analytics")

        st.caption(
            "Visualize spatial detection density for "
            "people, vehicles and all tracked objects."
        )

        heatmap_statistics = result.get(
            "heatmap_statistics",
            {}
        )

        total_points = heatmap_statistics.get(
            "total_movement_points", 0
        )

        person_points = heatmap_statistics.get(
            "person_movement_points", 0
        )

        vehicle_points = heatmap_statistics.get(
            "vehicle_movement_points", 0
        )

        # ---------------------------------------------
        # HEATMAP STATISTICS
        # ---------------------------------------------

        st.subheader("Movement Density Statistics")

        h1, h2, h3 = st.columns(3)

        h1.metric(
            "All Object Points",
            total_points
        )

        h2.metric(
            "Person Points",
            person_points
        )

        h3.metric(
            "Vehicle Points",
            vehicle_points
        )

        # ---------------------------------------------
        # HEATMAP FILE PATHS
        # ---------------------------------------------

        all_heatmap_path = result.get(
            "all_heatmap_path"
        )

        person_heatmap_path = result.get(
            "person_heatmap_path"
        )

        vehicle_heatmap_path = result.get(
            "vehicle_heatmap_path"
        )

        heatmap_items = [
            (
                "All Objects Heatmap",
                all_heatmap_path,
                total_points,
                "all_movement_heatmap.jpg"
            ),
            (
                "Person Movement Heatmap",
                person_heatmap_path,
                person_points,
                "person_movement_heatmap.jpg"
            ),
            (
                "Vehicle Movement Heatmap",
                vehicle_heatmap_path,
                vehicle_points,
                "vehicle_movement_heatmap.jpg"
            )
        ]

        # ---------------------------------------------
        # DISPLAY HEATMAP IMAGES
        # ---------------------------------------------

        st.subheader("Generated Heatmap Visualizations")

        heatmap_columns = st.columns(3)

        for column, item in zip(
            heatmap_columns,
            heatmap_items
        ):

            title, image_path, point_count, download_name = item

            with column:

                st.markdown(f"**{title}**")

                if image_path:

                    image_path = Path(image_path)

                    if image_path.exists() and point_count > 0:

                        st.image(
                            str(image_path),
                            caption=f"{point_count} detection points",
                            width="stretch"
                        )

                        st.download_button(
                            label=f"Download {title}",
                            data=image_path.read_bytes(),
                            file_name=download_name,
                            mime="image/jpeg",
                            key=f"download_{download_name}"
                        )

                    elif point_count == 0:

                        st.info(
                            "No movement points were recorded "
                            "for this object category."
                        )

                    else:

                        st.warning(
                            f"Heatmap image not found: {image_path}"
                        )

                else:

                    st.warning(
                        "Heatmap path was not returned by "
                        "the video processor."
                    )

        # ---------------------------------------------
        # HEATMAP EXPLANATION
        # ---------------------------------------------

        with st.expander("How to interpret these heatmaps"):

            st.write(
                """
                - **All Objects:** Combined detection density
                  of supported people and vehicle classes.
                - **People:** Spatial density of person detections.
                - **Vehicles:** Spatial density of vehicle detections.
                - **Hot regions:** Areas with more accumulated
                  detection observations.
                - **Cool regions:** Areas with fewer accumulated
                  detection observations.
                """
            )

            st.warning(
                "These heatmaps represent spatial detection density "
                "from processed frames, not exact distance travelled, "
                "speed or unique object journeys. Frame skipping affects "
                "the number of recorded observations."
            )

        # =============================================
        # SECTION 7: RESET ANALYTICS
        # =============================================

        st.divider()

        if st.button(
            "Clear Current Tracking Results"
        ):

            st.session_state["tracking_result"] = None

            st.rerun()
