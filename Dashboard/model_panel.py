import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent

@st.cache_data(show_spinner=False)
def predict_episode(episode):

    env = os.environ.copy()
    env["MAMBA_ROOT_PREFIX"] = str(
        Path.home() / "micromamba"
    )

    env["PYTHONDONTWRITEBYTECODE"] = "1"

    result = subprocess.run(
        [
            str(ROOT / "tools/bin/micromamba"),
            "run",
            "-n",
            "research311",
            "python",
            str(ROOT / "Dashboard/prediction_worker.py"),
            episode
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120
    )

    return json.loads(result.stdout)


def render_model_panel():

    st.header("Intelligent Sensor Recovery Monitor")

    st.info(
        "Actual trained-model inference using recorded "
        "validation observations. This is not a live CARLA connection."
    )

    dataset = pd.read_csv(
        ROOT /
        "Datasets/processed/research_dataset/dataset_manifest.csv"
    )

    available = dataset[
        (dataset["split"] == "validation") &
        (dataset["scenario"] != "healthy")
    ]

    episode = st.selectbox(
        "Select recorded fault episode",
        available["episode_id"].tolist()
    )

    try:

        with st.spinner("Executing original trained model..."):
            result = predict_episode(episode)

    except Exception as error:

        st.error(f"Prediction worker failed: {error}")
        return

    st.success(
        f"Original trained model connected: "
        f"{result['model']} | "
        f"{result['feature_count']} features"
    )

    frame = st.slider(
        "Simulation frame",
        min_value=0,
        max_value=result["frames"] - 1,
        value=min(60, result["frames"] - 1)
    )

    record = result["records"][frame]

    st.caption(
        f"Simulation time: {record['time_seconds']:.1f} seconds"
    )

    columns = st.columns(3)

    for col, name in zip(
        columns, ["camera", "lidar", "radar"]
    ):

        sensor = record["sensors"][name]

        with col:

            st.subheader(name.upper())

            if sensor["observed_fault"]:
                st.error("OBSERVABLE FAULT")
            else:
                st.success("OBSERVATION HEALTHY")

            p = sensor["probability"]

            if p is None or sensor["observed_fault"]:
                st.metric("Recurrence Risk", "N/A")
            else:
                st.metric(
                    "Model Recurrence Risk",
                    f"{p * 100:.2f}%"
                )
                st.progress(min(1.0, max(0.0, p)))

            if sensor["quarantined"]:
                st.warning("TRUST WITHHELD")
            else:
                st.success("TRUSTED SENSOR")

            if sensor["restored"]:
                st.success("RESTORATION EVENT")

            st.caption(
                "Received: "
                + str(sensor["received"])
                + " | Valid: "
                + str(sensor["valid"])
            )

    st.subheader("Recovery Supervisor")

    mode = record["mode"]

    if mode == "normal":
        st.success("NORMAL MODE")
    elif mode == "degraded":
        st.warning("DEGRADED MODE")
    else:
        st.error("FALLBACK MODE REQUESTED")

    st.write(
        "Recovery threshold:",
        result["policy"]["risk_threshold"]
    )

    st.write(
        "Minimum healthy recovery frames:",
        result["policy"]["dwell_frames"]
    )

    st.caption(
        "Risk scores are most relevant after sensor recovery. "
        "An active fault overrides predicted risk. "
        "The first 59 frames have insufficient prediction history."
    )

    st.subheader("Recent Model Risk History")

    recent = result["records"][
        max(0, frame - 59):frame + 1
    ]

    history = pd.DataFrame([
        {
            "Time": row["time_seconds"],
            **{
                name: (
                    row["sensors"][name]["probability"]
                    if not row["sensors"][name]["observed_fault"]
                    else None
                )
                for name in ["camera", "lidar", "radar"]
            }
        }
        for row in recent
    ])

    st.line_chart(history.set_index("Time"))

