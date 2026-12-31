import html
import json
import os
import shutil
import subprocess
import math
from pathlib import Path

import pandas as pd
import streamlit as st

SENSORS = ["camera", "lidar", "radar"]

LABELS = {
    "camera": "CAMERA",
    "lidar": "LiDAR",
    "radar": "RADAR"
}

MODE_COLORS = {
    "normal": "#2DD4BF",
    "degraded": "#FBBF24",
    "fallback": "#F87171",
    "collision_stop": "#F87171"
}


def replay_records(rows):

    records = []

    for row in rows:

        response = row["response"]

        item = {
            "frame": row["step"],
            "mode": row["actual_command_mode"],
            "speed_kmh": row["speed_kmh"]
        }

        for i, sensor in enumerate(SENSORS):

            item[sensor + "_fault"] = (
                response["observed_faults"][i]
            )

            item[sensor + "_quarantined"] = (
                response["quarantined"][i]
            )

            item[sensor + "_restored"] = (
                response["restored"][i]
            )

            item[sensor + "_risk"] = (
                response["risk"][i]
            )

        records.append(item)

    return records


def event_history(records, frame):

    events = []
    previous = None

    for row in records[:frame + 1]:

        if previous is None or (
            row["mode"] != previous["mode"]
        ):

            events.append({
                "Frame": row["frame"],
                "Sensor": "Vehicle",
                "Event": "Mode: " + row["mode"].upper()
            })

        for sensor in SENSORS:

            fault = bool(row[sensor + "_fault"])

            old_fault = (
                bool(previous[sensor + "_fault"])
                if previous else False
            )

            if fault != old_fault:

                events.append({
                    "Frame": row["frame"],
                    "Sensor": LABELS[sensor],
                    "Event": (
                        "Fault detected"
                        if fault
                        else "Observation recovered"
                    )
                })

            if row[sensor + "_restored"]:

                events.append({
                    "Frame": row["frame"],
                    "Sensor": LABELS[sensor],
                    "Event": "Restoration permitted"
                })

        previous = row

    return events


def sensor_state(row, sensor):

    if row[sensor + "_fault"]:
        return "FAULT DETECTED", "#F87171"

    if row[sensor + "_quarantined"]:
        return "WITHHELD", "#FBBF24"

    return "TRUSTED", "#2DD4BF"


def render_vehicle(records, frame):

    row = records[frame]

    mode = html.escape(
        str(row["mode"]).upper()
    )

    color = MODE_COLORS.get(
        row["mode"], "#94A3B8"
    )

    st.subheader("Vehicle control center")

    left, right = st.columns([1.2, 1])

    with left:

        chips = []

        for sensor in SENSORS:

            state, tint = sensor_state(
                row, sensor
            )

            risk = row[sensor + "_risk"]

            risk_text = (
                "Unavailable"
                if pd.isna(risk)
                else f"{float(risk):.1%}"
            )

            chips.append(f"""
            <div style="
                background:#122238;
                border:1px solid {tint};
                border-radius:10px;
                padding:12px;
                text-align:center;
                flex:1;">
                <strong>{LABELS[sensor]}</strong>
                <div style="color:{tint};
                    font-size:12px;
                    margin-top:8px;">
                    {state}
                </div>
                <div style="font-size:20px;
                    margin-top:5px;">
                    {risk_text}
                </div>
            </div>
            """)

        st.html(f"""
        <div style="
            background:#0D1B2B;
            border:1px solid #30465C;
            border-radius:18px;
            padding:20px;">

            <div style="
                text-align:center;
                letter-spacing:1px;
                font-weight:bold;
                color:{color};">
                {mode}
            </div>

            <div style="
                position:relative;
                margin:22px auto;
                width:92px;
                height:165px;
                border-radius:34px;
                background:linear-gradient(
                    90deg,#38536C,#7C9AB0,#38536C
                );
                border:2px solid {color};
                box-shadow:0 0 22px {color}44;">

                <div style="
                    position:absolute;
                    top:25px;left:12px;right:12px;
                    height:35px;
                    background:#0A1522;
                    border-radius:14px 14px 5px 5px;">
                </div>

                <div style="
                    position:absolute;
                    top:70px;left:27px;
                    width:34px;height:34px;
                    border:3px solid #38BDF8;
                    background:#101D2E;
                    border-radius:50%;">
                </div>

                <div style="
                    position:absolute;
                    bottom:20px;left:12px;right:12px;
                    height:25px;
                    background:#0A1522;
                    border-radius:5px 5px 12px 12px;">
                </div>
            </div>

            <div style="
                display:flex;
                flex-wrap:wrap;
                gap:8px;">
                {''.join(chips)}
            </div>

        </div>
        """)

        st.caption(
            "Illustrative vehicle diagram. "
            "Not a camera feed or measured sensor placement."
        )

    with right:

        if "speed_kmh" in row:

            speed = max(
                0.0,
                float(row["speed_kmh"])
            )

            maximum = max(
                20, math.ceil(speed / 10) * 10
            )

            degrees = 360 * min(
                speed / maximum, 1
            )

            st.html(f"""
            <div style="
                border:1px solid #30465C;
                border-radius:18px;
                background:#0D1B2B;
                padding:20px;
                text-align:center;">

                <div style="
                    font-size:13px;
                    color:#94A3B8;">
                    RECORDED VEHICLE SPEED
                </div>

                <div style="
                    width:165px;height:165px;
                    border-radius:50%;
                    margin:22px auto;
                    padding:12px;
                    background:conic-gradient(
                        #2DD4BF {degrees:.2f}deg,
                        #26384B 0deg
                    );">

                    <div style="
                        width:100%;height:100%;
                        background:#0D1B2B;
                        border-radius:50%;
                        display:flex;
                        flex-direction:column;
                        align-items:center;
                        justify-content:center;">

                        <div style="
                            font-size:34px;
                            font-weight:bold;">
                            {speed:.1f}
                        </div>

                        <div style="color:#94A3B8;">
                            km/h
                        </div>

                    </div>
                </div>

                <div style="color:#94A3B8;">
                    Display scale: 0–{maximum} km/h
                </div>
            </div>
            """)

        else:

            st.metric(
                "Supervisor mode",
                mode
            )

            st.info(
                "Offline counterfactual fault experiment. "
                "Vehicle speed and motion are not simulated."
            )

        trusted = sum(
            not row[s + "_quarantined"]
            for s in SENSORS
        )

        st.metric(
            "Trusted sensors",
            f"{trusted} / 3"
        )

    events = event_history(records, frame)

    st.subheader("Recent fault and recovery events")

    if events:

        st.dataframe(
            pd.DataFrame(events[-12:][::-1]),
            hide_index=True,
            use_container_width=True
        )

    else:
        st.info("No events recorded up to this frame.")


def run_fault_experiment(root, settings):

    executable = (
        os.environ.get("MAMBA_EXE")
        or shutil.which("micromamba")
        or str(root / "tools/bin/micromamba")
    )

    process = subprocess.run(
        [
            executable,
            "run",
            "-n",
            "research311",
            "python",
            str(root / "Dashboard/v3/fault_lab_worker.py"),
            json.dumps(settings)
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=180
    )

    if process.returncode != 0:

        raise RuntimeError(
            process.stderr[-3000:]
        )

    return json.loads(process.stdout)


def render_fault_lab(root):

    st.title("Interactive Sensor Fault Lab")

    st.info(
        "Actual trained-model inference on recorded validation "
        "telemetry with user-defined synthetic sensor dropouts. "
        "This is not live CARLA vehicle control."
    )

    manifest = pd.read_csv(
        root /
        "Datasets/processed/research_dataset/dataset_manifest.csv"
    )

    episodes = manifest[
        (manifest["split"] == "validation")
        & (manifest["scenario"] == "healthy")
    ]["episode_id"].tolist()

    with st.form("vehicle_fault_configuration"):

        episode = st.selectbox(
            "Reference episode",
            episodes
        )

        policy = st.selectbox(
            "Recovery model",
            ["proposed_v3", "proposed_v1"],
            format_func=lambda x: (
                "Proposed V3 — calibrated recovery"
                if x == "proposed_v3"
                else "Proposed V1 — original recovery"
            )
        )

        sensors = st.multiselect(
            "Inject failure into sensors",
            SENSORS,
            default=["camera"]
        )

        col1, col2 = st.columns(2)

        with col1:

            start = st.slider(
                "Fault start frame",
                60, 850, 100
            )

            duration = st.slider(
                "Fault duration (frames)",
                5, 100, 20
            )

        with col2:

            recurrent = st.checkbox(
                "Inject recurrent failure",
                value=True
            )

            gap = st.slider(
                "Recovery gap (frames)",
                5, 150, 50
            )

        submitted = st.form_submit_button(
            "Run Fault Experiment"
        )

    if submitted:

        if not sensors:

            st.warning("Select at least one sensor.")
            return

        settings = {
            "episode": episode,
            "policy": policy,
            "sensors": sensors,
            "start": start,
            "duration": duration,
            "gap": gap,
            "recurrent": recurrent
        }

        try:

            with st.spinner(
                "Running actual model inference..."
            ):

                result = run_fault_experiment(
                    root,
                    settings
                )

            st.session_state[
                "vehicle_lab_result"
            ] = result

            st.session_state[
                "vehicle_lab_frame"
            ] = start

        except Exception as exc:

            st.error(str(exc))
            return

    result = st.session_state.get(
        "vehicle_lab_result"
    )

    if result is None:

        st.info(
            "Configure a fault and run the experiment."
        )

        return

    records = result["records"]
    df = pd.DataFrame(records)

    st.success("Actual model inference completed.")

    st.write(
        "Executed policy:",
        result["selected_policy"]
    )

    st.caption(
        "Reference episode: " + result["episode"]
    )

    st.write(
        "Executed fault settings:",
        result["experiment_settings"]
    )

    counts = df["mode"].value_counts()

    columns = st.columns(4)

    columns[0].metric(
        "Injected sensor-frames",
        result["injected_frames"]
    )

    for col, mode in zip(
        columns[1:],
        ["normal", "degraded", "fallback"]
    ):

        col.metric(
            mode.title() + " frames",
            int(counts.get(mode, 0))
        )

    frame = st.slider(
        "Inspect experiment frame",
        min_value=0,
        max_value=len(records) - 1,
        key="vehicle_lab_frame"
    )

    render_vehicle(records, frame)

    st.subheader("Recurrence risk history")

    st.line_chart(
        df.set_index("time")[
            [s + "_risk" for s in SENSORS]
        ]
    )

    st.caption(
        "Unavailable scores are intentionally left blank. "
        "These scores are not certified probabilities "
        "of real-world sensor failure."
    )

    st.subheader("Recovery decisions")

    st.dataframe(
        df[
            ["frame", "mode"]
            + [s + "_quarantined" for s in SENSORS]
            + [s + "_restored" for s in SENSORS]
        ],
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Export experiment telemetry",
        df.to_csv(index=False),
        "interactive_fault_experiment.csv",
        "text/csv"
    )

    st.caption(
        "User-generated demonstration. "
        "Excluded from frozen independent research results."
    )
