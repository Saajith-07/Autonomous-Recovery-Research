import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

st.set_page_config(
    page_title="Interactive Fault Injection",
    layout="wide"
)

st.title("Interactive Sensor Fault Injection")

st.info(
    "Recorded CARLA telemetry with user-defined synthetic "
    "dropouts. Actual trained-model inference. "
    "This is not live vehicle control."
)

manifest = pd.read_csv(
    ROOT / "Datasets/processed/research_dataset/dataset_manifest.csv"
)

episodes = manifest[
    (manifest["split"] == "validation") &
    (manifest["scenario"] == "healthy")
]["episode_id"].tolist()

episode = st.selectbox(
    "Recorded reference episode", episodes
)

with st.form("fault_configuration"):
    sensors = st.multiselect(
        "Sensors to fail",
        ["camera", "lidar", "radar"],
        default=["camera"]
    )

    start = st.slider(
        "Fault start frame", 60, 850, 100
    )

    duration = st.slider(
        "Fault duration (frames)", 5, 100, 20
    )

    recurrent = st.checkbox(
        "Inject a second failure", value=True
    )

    gap = st.slider(
        "Recovery gap (frames)", 5, 150, 50
    )

    submitted = st.form_submit_button(
        "Run Fault Experiment"
    )

@st.cache_data(show_spinner=False)
def run_experiment(settings):
    executable = os.environ.get(
        "MAMBA_EXE",
        str(ROOT / "tools/bin/micromamba")
    )

    process = subprocess.run(
        [
            executable, "run", "-n", "research311",
            "python",
            str(ROOT / "Dashboard/interactive_fault_worker.py"),
            json.dumps(settings)
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180
    )

    if process.returncode != 0:
        raise RuntimeError(process.stderr[-2000:])

    return json.loads(process.stdout)

if submitted:
    if not sensors:
        st.warning("Select at least one sensor.")
        st.stop()

    settings = {
        "episode": episode,
        "sensors": sensors,
        "start": start,
        "duration": duration,
        "recurrent": recurrent,
        "gap": gap
    }

    with st.spinner("Running trained recurrence model..."):
        try:
            st.session_state["fault_result"] = run_experiment(
                settings
            )
        except Exception as exc:
            st.error(str(exc))
            st.stop()

result = st.session_state.get("fault_result")

if result is None:
    st.info("Configure a fault and run the experiment.")
    st.stop()

df = pd.DataFrame(result["records"])

st.success("Actual model inference completed.")
st.caption("Executed reference episode: " + result["episode"])

counts = df["mode"].value_counts()

cols = st.columns(4)

cols[0].metric(
    "Injected sensor-frames", result["injected_frames"]
)

for col, mode in zip(
    cols[1:], ["normal", "degraded", "fallback"]
):
    col.metric(
        mode.title() + " frames", int(counts.get(mode, 0))
    )

frame = st.slider(
    "Inspect simulation frame",
    0, len(df) - 1, 100
)

row = df.iloc[frame]

st.subheader("Operating mode: " + row["mode"].upper())

for col, sensor in zip(
    st.columns(3), ["camera", "lidar", "radar"]
):
    with col:
        st.subheader(sensor.upper())

        if row[sensor + "_fault"]:
            st.error("Observed fault")
        else:
            st.success("Observation healthy")

        if row[sensor + "_quarantined"]:
            st.warning("Quarantined")
        else:
            st.info("Trusted")

        risk = row[sensor + "_risk"]

        st.metric(
            "Recurrence model score",
            "N/A" if pd.isna(risk) else f"{risk:.1%}"
        )

        if row[sensor + "_restored"]:
            st.success("Restored at this frame")

st.subheader("Recurrence risk history")

st.line_chart(
    df.set_index("time")[
        ["camera_risk", "lidar_risk", "radar_risk"]
    ]
)

st.caption(
    "Risk scores are shown only after an observed fault "
    "when the sensor is currently producing a healthy "
    "observation. Scores are not certified probabilities "
    "of real-world failure."
)

st.subheader("Operating mode timeline")

mode_series = df["mode"].map(
    {"normal": 0, "degraded": 1, "fallback": 2}
)

st.line_chart(
    pd.DataFrame({
        "Time (seconds)": df["time"],
        "Mode": mode_series
    }).set_index("Time (seconds)")
)

st.caption("0 = Normal, 1 = Degraded, 2 = Fallback")

st.download_button(
    "Export experiment trace",
    df.to_csv(index=False),
    "interactive_fault_trace.csv",
    "text/csv"
)
