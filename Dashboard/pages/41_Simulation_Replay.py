import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "Dashboard"))

from live_trace_reader import read_trace

st.set_page_config(
    page_title="Simulation Replay",
    layout="wide"
)

st.title("CARLA Simulation Replay")

st.info(
    "Offline playback of actual recorded CARLA telemetry. "
    "No live vehicle connection or GPU is required."
)

traces = sorted(
    list(
        (ROOT / "Results/closed_loop").glob(
            "*/live_trace.jsonl"
        )
    ) +
    list(
        (ROOT / "Dashboard/live_runs").glob(
            "*/live_trace.jsonl"
        )
    ),
    reverse=True
)

if not traces:
    st.warning("No recorded simulation traces found.")
    st.stop()

choices = {
    str(path.relative_to(ROOT)): path
    for path in traces
}

selection = st.selectbox(
    "Recorded simulation",
    list(choices)
)

rows = read_trace(choices[selection])

if not rows:
    st.warning("Selected trace contains no completed frames.")
    st.stop()

state = st.session_state

if state.get("replay_source") != selection:
    state["replay_source"] = selection
    state["replay_frame"] = 0
    state["replay_playing"] = False
    state["replay_clock"] = time.monotonic()

def play():
    if state["replay_frame"] >= len(rows) - 1:
        state["replay_frame"] = 0

    state["replay_playing"] = True
    state["replay_clock"] = time.monotonic()

def pause():
    state["replay_playing"] = False

def restart():
    state["replay_playing"] = False
    state["replay_frame"] = 0

speed = st.selectbox(
    "Playback speed",
    [0.5, 1.0, 2.0, 4.0],
    index=1,
    format_func=lambda x: f"{x:g}x"
)

@st.fragment(run_every=0.5)
def replay():

    if state["replay_playing"]:
        now = time.monotonic()

        advance = int(
            (now - state["replay_clock"]) * 10 * speed
        )

        if advance > 0:
            state["replay_frame"] = min(
                state["replay_frame"] + advance,
                len(rows) - 1
            )

            state["replay_clock"] += advance / (10 * speed)

        if state["replay_frame"] >= len(rows) - 1:
            state["replay_playing"] = False

    controls = st.columns(3)

    controls[0].button(
        "Play",
        on_click=play,
        disabled=state["replay_playing"],
        use_container_width=True
    )

    controls[1].button(
        "Pause",
        on_click=pause,
        disabled=not state["replay_playing"],
        use_container_width=True
    )

    controls[2].button(
        "Restart",
        on_click=restart,
        use_container_width=True
    )

    frame = st.slider(
        "Recorded simulation frame",
        min_value=0,
        max_value=len(rows) - 1,
        key="replay_frame",
        disabled=state["replay_playing"]
    )

    current = rows[frame]
    response = current["response"]

    st.progress((frame + 1) / len(rows))

    st.caption(
        f"Control step: {frame + 1}/{len(rows)} | "
        f"Elapsed simulation time: {frame / 10:.1f} s"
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
        "Latency",
        f'{current["roundtrip_latency_ms"]:.2f} ms'
    )

    cols[3].metric(
        "Operating mode",
        current["actual_command_mode"].upper()
    )

    for j, (col, name) in enumerate(zip(
        st.columns(3),
        ["camera", "lidar", "radar"]
    )):
        with col:
            st.subheader(name.upper())

            if response["observed_faults"][j]:
                st.error("Observed sensor fault")
            else:
                st.success("Healthy observation")

            if name in current["injected_faults"]:
                st.warning("Injected fault active")

            if response["quarantined"][j]:
                st.warning("Sensor quarantined")
            else:
                st.info("Sensor trusted")

            risk = response["risk"][j]

            st.metric(
                "Raw recurrence score",
                "N/A" if risk is None else f"{risk:.1%}"
            )

            if response["restored"][j]:
                st.success("Restoration event")

    prefix = rows[:frame + 1]

    history = pd.DataFrame([
        {
            "Time (s)": row["step"] / 10,
            "Speed": row["speed_kmh"],
            "Throttle": row["control"]["throttle"],
            "Brake": row["control"]["brake"],
            "Steering": row["control"]["steer"],
            "Camera risk": row["response"]["risk"][0],
            "LiDAR risk": row["response"]["risk"][1],
            "Radar risk": row["response"]["risk"][2],
            "Mode": {
                "normal": 0,
                "degraded": 1,
                "fallback": 2,
                "collision_stop": 3
            }.get(row["actual_command_mode"])
        }
        for row in prefix
    ]).set_index("Time (s)")

    st.subheader("Vehicle speed history")
    st.line_chart(history[["Speed"]])

    st.subheader("Recurrence score history")
    st.line_chart(history[
        ["Camera risk", "LiDAR risk", "Radar risk"]
    ])

    st.subheader("Vehicle control history")
    st.line_chart(history[
        ["Throttle", "Brake", "Steering"]
    ])

    st.subheader("Safety mode timeline")
    st.line_chart(history[["Mode"]])

    st.caption(
        "0 = Normal | 1 = Degraded | "
        "2 = Fallback | 3 = Collision stop"
    )

    events = []

    for row in prefix:
        for sensor in row["injected_faults"]:
            events.append({
                "Frame": row["step"],
                "Sensor": sensor,
                "Event": "Injected dropout active"
            })

        for j, restored in enumerate(
            row["response"]["restored"]
        ):
            if restored:
                events.append({
                    "Frame": row["step"],
                    "Sensor": [
                        "camera", "lidar", "radar"
                    ][j],
                    "Event": "Sensor restored"
                })

    st.subheader("Fault and recovery events")

    if events:
        st.dataframe(
            pd.DataFrame(events),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.caption("No recorded fault or restoration yet.")

replay()

st.download_button(
    "Download original simulation trace",
    data=choices[selection].read_bytes(),
    file_name=choices[selection].parent.name + "_trace.jsonl",
    mime="application/x-ndjson"
)
