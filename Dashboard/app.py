import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "Results"

st.set_page_config(
    page_title="Autonomous Recovery Research",
    page_icon="🚘",
    layout="wide"
)

st.title("Autonomous Vehicle Safety Supervisor")

st.subheader(
    "History-Aware Sensor Failure Recurrence "
    "Prediction and Risk-Aware Recovery"
)

st.sidebar.title("Research Dashboard")
st.sidebar.info("CARLA 0.9.10\n\nOffline Evidence Mode")

st.caption(
    "Actual recorded experimental results. "
    "Live prediction and controls are not yet enabled."
)

runs = {}

for path in sorted(
    (RESULTS / "closed_loop").glob("*/results.json")
):
    try:
        report = json.loads(path.read_text())

        if "mode_counts" in report:
            runs[path.parent.name] = report

    except (OSError, ValueError):
        continue

if not runs:
    st.error("No compatible experiment results found.")
    st.stop()

selected = st.sidebar.selectbox(
    "Recorded experiment",
    list(runs)
)

report = runs[selected]

st.success("Recorded CARLA experimental evidence loaded.")

overview, recovery, evidence, monitoring = st.tabs([
    "Experiment Overview",
    "Recovery Performance",
    "Research Evidence",
    "Intelligent Sensor Monitor"
])

with overview:

    a, b, c, d = st.columns(4)

    a.metric(
        "Control Steps",
        report.get("recorded_control_steps", "N/A")
    )

    latency = report.get("mean_roundtrip_latency_ms")

    b.metric(
        "Mean Latency",
        f"{latency:.2f} ms" if latency is not None else "N/A"
    )

    distance = report.get("distance_travelled_m")

    c.metric(
        "Distance Travelled",
        f"{distance:.2f} m" if distance is not None else "N/A"
    )

    d.metric(
        "Collision Callbacks",
        report.get("collision_callbacks", "N/A")
    )

    st.subheader("Sensor Monitoring Scope")

    a, b, c = st.columns(3)

    a.info("RGB Camera\n\nVisual information")
    b.info("LiDAR\n\nSpatial information")
    c.info("Radar\n\nRange and velocity")

    st.subheader("Experiment Verification")

    for name, passed in report.get("checks", {}).items():

        label = name.replace("_", " ").title()

        if passed:
            st.success(f"PASS — {label}")
        else:
            st.error(f"FAIL — {label}")

with recovery:

    st.subheader("Recorded Vehicle Operating Modes")

    modes = report["mode_counts"]

    a, b, c = st.columns(3)

    a.metric("Normal", modes.get("normal", 0))
    b.metric("Degraded", modes.get("degraded", 0))
    c.metric("Fallback", modes.get("fallback", 0))

    data = pd.DataFrame({
        "Mode": ["Normal", "Degraded", "Fallback"],
        "Control Steps": [
            modes.get("normal", 0),
            modes.get("degraded", 0),
            modes.get("fallback", 0)
        ]
    })

    st.bar_chart(data.set_index("Mode"))

    a, b = st.columns(2)

    a.metric(
        "Restoration Events",
        report.get("restoration_events", "N/A")
    )

    b.metric(
        "Injected Fault Frames",
        report.get("injected_sensor_fault_frames", "N/A")
    )

with evidence:

    st.subheader("Research Publication Figures")

    figures = sorted(
        (RESULTS / "publication_figures").glob("*.png")
    )

    if figures:

        figure = st.selectbox(
            "Select Research Figure",
            figures,
            format_func=lambda p: p.stem.replace("_", " ")
        )

        st.image(str(figure))

    else:

        st.warning("Publication figures not found.")

    with st.expander("Original Experimental Results"):
        st.json(report)

st.sidebar.caption(
    "Vignan's Lara Institute of Technology and Science"
)


from model_panel import render_model_panel

with monitoring:
    render_model_panel()
