import os
import sys
import json
import time

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "Dashboard"))

from live_trace_reader import read_trace

RUNS = ROOT / "Dashboard/live_runs"

st.set_page_config(
    page_title="Live CARLA Monitor",
    layout="wide"
)

st.title("Live CARLA Safety Monitor")

st.caption(
    "Actual CARLA telemetry and trained supervisor output. "
    "This page monitors the simulation; it does not directly "
    "issue vehicle commands."
)

@st.fragment(run_every="1s")
def monitor():
    folders = sorted(
        [
            p for p in RUNS.glob("*")
            if p.is_dir() and (p / "status.json").exists()
        ],
        reverse=True
    )

    if not folders:
        st.info(
            "Awaiting a new live demonstration. "
            "Launch Dashboard/launch_live_demo.py "
            "using the CARLA environment."
        )
        return

    folder = folders[0]

    status = json.loads(
        (folder / "status.json").read_text()
    )

    state = status["state"]

    trace = folder / "live_trace.jsonl"

    rows = read_trace(trace)

    st.caption("Run ID: " + folder.name)

    if state in ["starting", "running"]:
        try:
            os.kill(status["launcher_pid"], 0)
            alive = True
        except OSError:
            alive = False

        if not alive:
            st.warning("Launcher is no longer running.")
        elif not rows:
            st.info("Waiting for first CARLA telemetry.")
        elif time.time() - trace.stat().st_mtime > 10:
            st.warning("Waiting for a fresh telemetry update.")
        else:
            st.success("Receiving live CARLA telemetry.")

    elif state == "completed":
        st.success("Simulation completed and verified.")
    elif state == "stopping":
        st.warning("Simulation is stopping.")
    else:
        st.error("Simulation failed or was interrupted.")

    if not rows:
        return

    current = rows[-1]
    response = current["response"]

    st.progress(
        min(len(rows) / 320, 1.0),
        text=f"Control steps: {len(rows)} / 320"
    )

    cols = st.columns(4)

    cols[0].metric(
        "Vehicle speed",
        f'{current["speed_kmh"]:.2f} km/h'
    )

    cols[1].metric(
        "Distance",
        f'{current["distance_m"]:.2f} m'
    )

    cols[2].metric(
        "Model round-trip",
        f'{current["roundtrip_latency_ms"]:.2f} ms'
    )

    cols[3].metric(
        "Observation delay",
        current["observation_delay_frames"]
    )

    mode = current["actual_command_mode"]

    st.subheader("Actual vehicle mode: " + mode.upper())

    if mode == "normal":
        st.success("Normal operation")
    elif mode == "degraded":
        st.warning("Reduced-speed operation")
    else:
        st.error("Braking / restricted operation")

    for j, (col, name) in enumerate(zip(
        st.columns(3),
        ["camera", "lidar", "radar"]
    )):
        with col:
            st.subheader(name.upper())

            if response["observed_faults"][j]:
                st.error("Observed fault")
            else:
                st.success("Observation healthy")

            if name in current["injected_faults"]:
                st.warning("Injected dropout active")

            if response["quarantined"][j]:
                st.warning("Quarantined")
            else:
                st.info("Trusted")

            risk = response["risk"][j]

            st.metric(
                "Raw recurrence score",
                "N/A" if risk is None
                else f"{risk:.1%}"
            )

            if response["restored"][j]:
                st.success("Sensor restored")

    st.subheader("Vehicle control commands")

    a, b, c = st.columns(3)

    a.metric(
        "Throttle",
        f'{current["control"]["throttle"]:.2f}'
    )

    b.metric(
        "Brake",
        f'{current["control"]["brake"]:.2f}'
    )

    c.metric(
        "Steering",
        f'{current["control"]["steer"]:.2f}'
    )

    df = pd.DataFrame([
        {
            "Step": row["step"],
            "Speed (km/h)": row["speed_kmh"],
            "Camera": row["response"]["risk"][0],
            "LiDAR": row["response"]["risk"][1],
            "Radar": row["response"]["risk"][2]
        }
        for row in rows
    ]).set_index("Step")

    st.subheader("Vehicle speed history")
    st.line_chart(df[["Speed (km/h)"]])

    st.subheader("Recurrence score history")
    st.line_chart(df[["Camera", "LiDAR", "Radar"]])

    st.caption(
        "Raw model scores are conditional risk estimates, "
        "not certified real-world failure probabilities."
    )

    result_file = folder / "results.json"

    if result_file.exists():
        st.subheader("Final simulation verification")

        result = json.loads(result_file.read_text())

        for name, passed in result["checks"].items():
            label = name.replace("_", " ").title()

            if passed:
                st.success("PASS — " + label)
            else:
                st.error("FAIL — " + label)

monitor()
