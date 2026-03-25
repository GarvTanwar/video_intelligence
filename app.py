import streamlit as st
import cv2
import tempfile
import time
import pandas as pd
from datetime import datetime

from utils.detector import detect_objects
from utils.reasoning import ActivityReasoner

st.set_page_config(page_title="Real-Time Activity Analyzer", layout="wide")
st.title("Real-Time Activity Analyzer")

# -----------------------------
# Session state
# -----------------------------
if "run_webcam" not in st.session_state:
    st.session_state.run_webcam = False

if "run_video" not in st.session_state:
    st.session_state.run_video = False

if "stop_requested" not in st.session_state:
    st.session_state.stop_requested = False

if "activity_log" not in st.session_state:
    st.session_state.activity_log = []

if "event_timeline" not in st.session_state:
    st.session_state.event_timeline = []

if "reasoner" not in st.session_state:
    st.session_state.reasoner = ActivityReasoner()

if "alert_counts" not in st.session_state:
    st.session_state.alert_counts = {
        "total": 0,
        "warning": 0,
        "critical": 0,
        "phone": 0,
        "absence": 0,
    }

if "latest_snapshot" not in st.session_state:
    st.session_state.latest_snapshot = None

if "latest_snapshot_time" not in st.session_state:
    st.session_state.latest_snapshot_time = None

if "latest_snapshot_alert" not in st.session_state:
    st.session_state.latest_snapshot_alert = None

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Settings")
source = st.sidebar.radio("Choose input source:", ["Webcam", "Upload Video"])
conf_threshold = st.sidebar.slider("Detection Confidence", 0.1, 1.0, 0.6, 0.05)
max_log_entries = st.sidebar.slider("Recent Log Size", 5, 50, 15, 1)
frame_delay = st.sidebar.slider("Frame Delay (seconds)", 0.01, 0.20, 0.05, 0.01)

# -----------------------------
# Layout
# -----------------------------
top_metrics = st.columns(4)
metric_session = top_metrics[0].empty()
metric_total_alerts = top_metrics[1].empty()
metric_warning_alerts = top_metrics[2].empty()
metric_critical_alerts = top_metrics[3].empty()

left_col, right_col = st.columns([1.6, 1])

with left_col:
    st.subheader("Live Video")
    frame_placeholder = st.empty()

    st.subheader("Latest Alert Snapshot")
    snapshot_placeholder = st.empty()
    snapshot_info_placeholder = st.empty()

with right_col:
    st.subheader("Analysis Dashboard")
    status_placeholder = st.empty()
    alert_placeholder = st.empty()
    presence_placeholder = st.empty()
    counts_placeholder = st.empty()
    objects_placeholder = st.empty()
    timeline_placeholder = st.empty()
    log_placeholder = st.empty()

# -----------------------------
# Helpers
# -----------------------------
def stop_all():
    st.session_state.run_webcam = False
    st.session_state.run_video = False
    st.session_state.stop_requested = True


def reset_reasoner():
    st.session_state.reasoner = ActivityReasoner()


def reset_monitoring_data():
    st.session_state.activity_log = []
    st.session_state.event_timeline = []
    st.session_state.alert_counts = {
        "total": 0,
        "warning": 0,
        "critical": 0,
        "phone": 0,
        "absence": 0,
    }
    st.session_state.latest_snapshot = None
    st.session_state.latest_snapshot_time = None
    st.session_state.latest_snapshot_alert = None


def add_log_entry(activity, alert, presence_text, severity):
    timestamp = datetime.now().strftime("%H:%M:%S")
    entry = {
        "time": timestamp,
        "activity": activity,
        "alert": alert,
        "presence": presence_text,
        "severity": severity,
    }

    if (
        not st.session_state.activity_log
        or st.session_state.activity_log[-1]["activity"] != entry["activity"]
        or st.session_state.activity_log[-1]["alert"] != entry["alert"]
        or st.session_state.activity_log[-1]["presence"] != entry["presence"]
        or st.session_state.activity_log[-1]["severity"] != entry["severity"]
    ):
        st.session_state.activity_log.append(entry)

    st.session_state.activity_log = st.session_state.activity_log[-max_log_entries:]


def add_timeline_event(message, severity):
    timestamp = datetime.now().strftime("%H:%M:%S")
    event = {
        "time": timestamp,
        "message": message,
        "severity": severity,
    }

    if (
        not st.session_state.event_timeline
        or st.session_state.event_timeline[-1]["message"] != event["message"]
        or st.session_state.event_timeline[-1]["severity"] != event["severity"]
    ):
        st.session_state.event_timeline.append(event)

    st.session_state.event_timeline = st.session_state.event_timeline[-max_log_entries:]


def update_alert_counts(alert, severity):
    if alert == "Normal activity":
        return

    st.session_state.alert_counts["total"] += 1

    if severity == "warning":
        st.session_state.alert_counts["warning"] += 1
    elif severity == "critical":
        st.session_state.alert_counts["critical"] += 1

    if "Phone usage" in alert:
        st.session_state.alert_counts["phone"] += 1

    if "No person" in alert:
        st.session_state.alert_counts["absence"] += 1


def capture_snapshot(frame_rgb, alert):
    st.session_state.latest_snapshot = frame_rgb.copy()
    st.session_state.latest_snapshot_time = datetime.now().strftime("%H:%M:%S")
    st.session_state.latest_snapshot_alert = alert


def render_metrics(session_duration):
    mins = session_duration // 60
    secs = session_duration % 60
    metric_session.metric("Session Duration", f"{mins:02d}:{secs:02d}")
    metric_total_alerts.metric("Total Alerts", st.session_state.alert_counts["total"])
    metric_warning_alerts.metric("Warnings", st.session_state.alert_counts["warning"])
    metric_critical_alerts.metric("Critical", st.session_state.alert_counts["critical"])


def render_object_counts(object_counts):
    tracked_classes = ["person", "laptop", "cell phone", "chair", "book"]

    lines = []
    for cls in tracked_classes:
        count = object_counts.get(cls, 0)
        lines.append(f"- **{cls.title()}**: {count}")

    counts_placeholder.markdown("### Object Counts\n" + "\n".join(lines))


def render_detected_objects(detected_details):
    if detected_details:
        lines = [f"- {item['class']} ({item['confidence']:.2f})" for item in detected_details]
        objects_placeholder.markdown("### Detected Objects\n" + "\n".join(lines))
    else:
        objects_placeholder.markdown("### Detected Objects\nNo objects detected")


def render_timeline():
    if st.session_state.event_timeline:
        lines = []
        for item in reversed(st.session_state.event_timeline):
            prefix = "🔴" if item["severity"] == "critical" else "🟡" if item["severity"] == "warning" else "🟢"
            lines.append(f"- {prefix} [{item['time']}] {item['message']}")
        timeline_placeholder.markdown("### Event Timeline\n" + "\n".join(lines))
    else:
        timeline_placeholder.markdown("### Event Timeline\nNo events yet")


def render_log():
    if st.session_state.activity_log:
        lines = []
        for item in reversed(st.session_state.activity_log):
            lines.append(
                f"- [{item['time']}] {item['activity']} | {item['alert']} | {item['presence']} | {item['severity']}"
            )
        log_placeholder.markdown("### Recent Activity Log\n" + "\n".join(lines))
    else:
        log_placeholder.markdown("### Recent Activity Log\nNo events yet")


def render_alert_box(alert, severity):
    if severity == "critical":
        alert_placeholder.error(f"Alert Status: {alert}")
    elif severity == "warning":
        alert_placeholder.warning(f"Alert Status: {alert}")
    else:
        alert_placeholder.success(f"Alert Status: {alert}")


def render_snapshot():
    if st.session_state.latest_snapshot is not None:
        snapshot_placeholder.image(st.session_state.latest_snapshot, channels="RGB", width="stretch")
        snapshot_info_placeholder.markdown(
            f"**Captured at:** {st.session_state.latest_snapshot_time}  \n"
            f"**Alert:** {st.session_state.latest_snapshot_alert}"
        )
    else:
        snapshot_placeholder.info("No alert snapshot captured yet.")
        snapshot_info_placeholder.empty()


def render_dashboard(result, detected_details):
    render_metrics(result["session_duration"])

    status_placeholder.markdown(f"### Current Activity\n**{result['activity']}**")
    render_alert_box(result["alert"], result["severity"])
    presence_placeholder.markdown(f"### Presence Timer\n**{result['presence_text']}**")

    render_object_counts(result["object_counts"])
    render_detected_objects(detected_details)
    render_timeline()
    render_log()
    render_snapshot()


def process_stream(cap, mode):
    previous_activity = None
    previous_alert = None
    previous_presence = None
    previous_severity = None

    while cap.isOpened():
        if st.session_state.stop_requested:
            break

        ret, frame = cap.read()
        if not ret:
            break

        annotated_frame, detected_classes, detected_details = detect_objects(
            frame, conf_threshold=conf_threshold
        )

        result = st.session_state.reasoner.update(detected_classes)

        activity = result["activity"]
        alert = result["alert"]
        presence_text = result["presence_text"]
        severity = result["severity"]

        frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        if (
            activity != previous_activity
            or alert != previous_alert
            or presence_text != previous_presence
            or severity != previous_severity
        ):
            add_log_entry(activity, alert, presence_text, severity)
            add_timeline_event(f"{activity} | {alert}", severity)

            if alert != "Normal activity":
                update_alert_counts(alert, severity)
                capture_snapshot(frame_rgb, alert)

            previous_activity = activity
            previous_alert = alert
            previous_presence = presence_text
            previous_severity = severity

        frame_placeholder.image(frame_rgb, channels="RGB", width="stretch")
        render_dashboard(result, detected_details)

        time.sleep(frame_delay)

    cap.release()

    if mode == "webcam":
        st.session_state.run_webcam = False
    else:
        st.session_state.run_video = False

    st.session_state.stop_requested = False




# -----------------------------
# Controls
# -----------------------------
c1, c2, c3, c4 = st.columns(4)

with c1:
    if source == "Webcam":
        if st.button("Start Webcam"):
            st.session_state.stop_requested = False
            st.session_state.run_video = False
            st.session_state.run_webcam = True
            reset_reasoner()
            reset_monitoring_data()
    else:
        start_video = st.button("Start Video")

with c2:
    if source == "Webcam":
        if st.button("Stop Webcam"):
            stop_all()
    else:
        if st.button("Stop Video"):
            stop_all()

with c3:
    if st.button("Clear Monitoring Data"):
        reset_monitoring_data()
        reset_reasoner()

with c4:
    if st.session_state.activity_log:
        df = pd.DataFrame(st.session_state.activity_log)
        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Log CSV",
            data=csv_data,
            file_name="activity_log.csv",
            mime="text/csv",
        )
    else:
        st.button("Download Log CSV", disabled=True)
    

# -----------------------------
# Input modes
# -----------------------------
if source == "Webcam":
    if st.session_state.run_webcam:
        cap = cv2.VideoCapture(0)
        process_stream(cap, "webcam")
    else:
        render_snapshot()

else:
    uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

    if uploaded_file is not None and start_video:
        st.session_state.stop_requested = False
        st.session_state.run_webcam = False
        st.session_state.run_video = True
        reset_reasoner()
        reset_monitoring_data()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
            tfile.write(uploaded_file.read())
            temp_video_path = tfile.name

        cap = cv2.VideoCapture(temp_video_path)
        process_stream(cap, "video")
    else:
        render_snapshot()