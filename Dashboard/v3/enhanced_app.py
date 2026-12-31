import json
import hashlib
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

LIVE = ROOT / "Results/v3/vehicle_trials"

STATS = ROOT / "Results/v3/statistical_analysis"

import sys

sys.path.insert(
    0, str(ROOT / "Dashboard/v3")
)

from vehicle_control import (
    render_vehicle,
    replay_records,
    render_fault_lab
)

st.set_page_config(
    page_title="Autonomous Recovery | Research Dashboard",
    page_icon="🚘",
    layout="wide"
)


PROJECT_TITLE = (
    "A Multi-Sensor Failure Prediction and "
    "Risk-Aware Recovery Framework for Autonomous Vehicles"
)

st.markdown("""
<style>
    .stApp {
        background: #09121F;
    }

    [data-testid="stSidebar"] {
        background: #101D2E;
        border-right: 1px solid #26374A;
    }

    .block-container {
        padding-top: 2.3rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    h1 {
        font-size: clamp(1.65rem, 3vw, 2.5rem) !important;
        color: #F1F5F9 !important;
        line-height: 1.25 !important;
    }

    h2, h3 {
        color: #E2E8F0 !important;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(
            145deg, #16263B, #101C2C
        );
        border: 1px solid #2B4057;
        border-radius: 14px;
        padding: 18px;
        min-height: 112px;
    }

    [data-testid="stMetricLabel"] {
        color: #A8B9CC;
    }

    [data-testid="stMetricValue"] {
        color: #F8FAFC;
        font-weight: 700;
        font-size: clamp(1.2rem, 2.4vw, 2rem);
    }

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
        border: 1px solid #36516A;
        border-radius: 9px;
        background: #14263A;
        color: #E2E8F0;
    }

    [data-testid="stButton"] button:hover {
        border-color: #2DD4BF;
        color: #5EEAD4;
    }

    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    [data-testid="stSidebar"] h1 {
        font-size: 1.5rem !important;
        color: #5EEAD4 !important;
    }

    [data-testid="stVegaLiteChart"] {
        border: 1px solid #26374A;
        border-radius: 12px;
        padding: 12px;
        background: #101D2E;
    }

    hr {
        border-color: #26374A;
    }
</style>
""", unsafe_allow_html=True)

COLORS = {
    "short_history": "#64748b",
    "proposed_v1": "#60A5FA",
    "proposed_v3": "#2DD4BF"
}

POLICY_LABELS = {
    "short_history_predictive": "Short-history baseline",
    "proposed_risk_aware": "Proposed V1",
    "proposed_v3": "Proposed V3"
}

MODEL_LABELS = {
    "short_history": "Short-history baseline",
    "proposed_v1": "Proposed V1",
    "proposed_v3": "Proposed V3",
    "gru": "GRU",
    "tcn": "TCN",
    "transformer": "Transformer",
    "survival": "Survival analysis"
}


@st.cache_data
def read_csv(path):

    return pd.read_csv(path)


@st.cache_data
def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


vehicle = read_csv(
    str(STATS / "vehicle_comparison.csv")
)

prediction = read_csv(
    str(STATS / "prediction_comparison.csv")
)

paired = read_csv(
    str(STATS / "paired_vehicle_statistics.csv")
)

trials = read_csv(
    str(LIVE / "trial_summary.csv")
)

verification = read_json(
    str(STATS / "verification.json")
)

assert len(trials) == 168

assert trials["scenario_id"].nunique() == 56

assert verification[
    "all_implementation_checks_passed"
]


@st.cache_data
def load_trace(trial_id, expected_hash):

    path = LIVE / trial_id / "live_trace.jsonl"

    content = path.read_bytes()

    assert hashlib.sha256(
        content
    ).hexdigest() == expected_hash

    rows = [
        json.loads(line)
        for line in content.decode().splitlines()
    ]

    assert len(rows) == 600

    return rows


def policy_chart(column, label, percent=False):

    data = vehicle[
        ["policy", column]
    ].copy()

    data["Method"] = data["policy"].map(
        MODEL_LABELS
    )

    data["Value"] = data[column]

    if percent:

        data["Value"] *= 100

    chart = alt.Chart(data).mark_bar(
        cornerRadiusEnd=4
    ).encode(
        x=alt.X(
            "Value:Q",
            title=label
        ),
        y=alt.Y(
            "Method:N",
            title=None,
            sort=list(
                MODEL_LABELS[x]
                for x in COLORS
            )
        ),
        color=alt.Color(
            "policy:N",
            scale=alt.Scale(
                domain=list(COLORS),
                range=list(COLORS.values())
            ),
            legend=None
        ),
        tooltip=[
            "Method:N",
            alt.Tooltip(
                "Value:Q",
                format=".2f"
            )
        ]
    ).properties(
        height=160
    )

    st.altair_chart(
        chart,
        use_container_width=True
    )


st.sidebar.title("AUTONOMOUS RECOVERY")

st.sidebar.caption(
    "Research & Simulation Command Center"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Prediction evaluation",
        "Recovery policies",
        "Simulation replay",
        "Interactive fault lab",
        "Research evidence"
    ],
    key="navigation"
)


st.sidebar.divider()

st.sidebar.link_button(
    "Original research dashboard",
    "http://localhost:8501"
)

st.sidebar.link_button(
    "V3 research dashboard",
    "http://localhost:8502"
)

st.sidebar.caption(
    "These dashboards require their own running Streamlit servers."
)


st.sidebar.success(
    "168 of 168 independent trials verified"
)

st.sidebar.caption(
    "Offline analysis of recorded CARLA 0.9.10 telemetry."
)


if page != "Simulation replay":
    st.session_state["replay_playing"] = False

if page == "Overview":

    st.title(PROJECT_TITLE)

    st.caption(
        'Independent research results · Recorded CARLA experimental evidence'
    )

    columns = st.columns(4)

    columns[0].metric(
        "Verified live trials",
        len(trials)
    )

    columns[1].metric(
        "Matched routes",
        trials["scenario_id"].nunique()
    )

    columns[2].metric(
        "Control steps",
        f'{int(trials["control_steps"].sum()):,}'
    )

    columns[3].metric(
        "Prediction targets",
        f'{verification["matched_prediction_targets"]:,}'
    )

    a = vehicle.set_index("policy")

    v1 = a.loc["proposed_v1"]

    v3 = a.loc["proposed_v3"]

    latency_reduction = 100 * (
        1 -
        v3["mean_roundtrip_latency_ms"] /
        v1["mean_roundtrip_latency_ms"]
    )


    st.subheader("Experimental performance")

    extra = st.columns(3)

    extra[0].metric(
        "Completed V3 routes",
        int(v3["completed_routes"])
    )

    extra[1].metric(
        "Normal operation",
        f'{100*v3["mean_normal_rate"]:.2f}%'
        if "mean_normal_rate" in v3.index
        else "Not available"
    )

    extra[2].metric(
        "Healthy sensor-frames withheld",
        f'{int(v3["healthy_withheld_frames"]):,}'
    )

    st.subheader("Improvement over original V1")

    columns = st.columns(3)

    columns[0].metric(
        "Mean route progress",
        f'{100*v3["mean_route_progress"]:.2f}%',
        delta=(
            f'{100*(v3["mean_route_progress"]-v1["mean_route_progress"]):+.2f} pp'
        )
    )

    columns[1].metric(
        "Mean inference latency",
        f'{v3["mean_roundtrip_latency_ms"]:.2f} ms',
        delta=f"-{latency_reduction:.2f}%",
        delta_color="inverse"
    )

    columns[2].metric(
        "Fallback rate",
        f'{v3["mean_fallback_rate"]*100:.2f}%',
        delta=(
            f'{100*(v3["mean_fallback_rate"]-v1["mean_fallback_rate"]):+.2f} pp'
        ),
        delta_color="inverse"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Route progress")

        policy_chart(
            "mean_route_progress",
            "Mean route progress (%)",
            percent=True
        )

    with right:

        st.subheader("Live prediction latency")

        policy_chart(
            "mean_roundtrip_latency_ms",
            "Mean roundtrip latency (ms)"
        )

    st.warning(
        "V3 improves V1 but does not outperform the "
        "short-history baseline in route progress or "
        "independent prediction average precision."
    )

    st.info(
        "The experiments use synthetic telemetry-level "
        "sensor failures. They are not real-world "
        "autonomous vehicle safety certification."
    )

elif page == "Prediction evaluation":

    st.title("Independent recurrence prediction")

    families = [
        "pooled"
    ] + sorted(
        set(prediction["fault_family"]) -
        {"pooled"}
    )

    family = st.selectbox(
        "Fault family",
        families,
        format_func=lambda value: (
            "All fault families"
            if value == "pooled"
            else value.replace("_", " ").title()
        ),
        key="fault_family"
    )

    data = prediction[
        prediction["fault_family"] == family
    ].copy()

    data["Model"] = data["model"].map(
        MODEL_LABELS
    )

    data["AP (%)"] = (
        data["average_precision"] * 100
    )

    data["ROC-AUC (%)"] = (
        data["roc_auc"] * 100
    )

    prevalence = (
        float(data["positive_rate"].iloc[0]) * 100
    )

    columns = st.columns(3)

    columns[0].metric(
        "Matched targets",
        f'{int(data["targets"].iloc[0]):,}'
    )

    columns[1].metric(
        "Positive prevalence",
        f"{prevalence:.2f}%"
    )

    columns[2].metric(
        "Compared predictors",
        len(data)
    )

    bars = alt.Chart(data).mark_bar(
        cornerRadiusEnd=4
    ).encode(
        x=alt.X(
            "AP (%):Q",
            scale=alt.Scale(domain=[0, 100])
        ),
        y=alt.Y(
            "Model:N",
            sort="-x",
            title=None
        ),
        color=alt.condition(
            alt.datum.model == "proposed_v3",
            alt.value("#2DD4BF"),
            alt.value("#7894BA")
        ),
        tooltip=[
            "Model:N",
            alt.Tooltip(
                "AP (%):Q",
                format=".2f"
            )
        ]
    )

    reference = alt.Chart(
        pd.DataFrame({
            "prevalence": [prevalence]
        })
    ).mark_rule(
        color="#FBBF24",
        strokeDash=[6, 4]
    ).encode(
        x="prevalence:Q"
    )

    st.altair_chart(
        (bars + reference).properties(
            height=320
        ),
        use_container_width=True
    )

    st.caption(
        "Dashed line: positive-class prevalence, "
        "the non-informative average precision reference."
    )

    st.dataframe(
        data[[
            "Model",
            "AP (%)",
            "ROC-AUC (%)",
            "brier_score",
            "log_loss"
        ]].round(4),
        hide_index=True,
        use_container_width=True
    )

    pooled = read_csv(
        str(STATS / "primary_prediction_bootstrap.csv")
    ).iloc[0]

    st.subheader(
        "Primary pooled prediction comparison"
    )

    st.write(
        "V3 minus short-history baseline AP:"
    )

    st.metric(
        "Average precision difference",
        f'{100*pooled["difference"]:+.2f} pp'
    )

    st.write(
        f'95% cluster-bootstrap interval: '
        f'{100*pooled["ci_lower"]:+.2f} to '
        f'{100*pooled["ci_upper"]:+.2f} pp.'
    )

    st.caption(
        "Prediction evaluation uses a common short-history "
        "reference trajectory for all models."
    )

elif page == "Recovery policies":

    st.title("Recovery performance and statistical evidence")

    left, right = st.columns(2)

    with left:

        st.subheader("Fallback operation")

        policy_chart(
            "mean_fallback_rate",
            "Fallback rate (%)",
            percent=True
        )

        st.subheader("Healthy sensor withholding")

        policy_chart(
            "healthy_withheld_frames",
            "Observably healthy sensor-frames withheld"
        )

    with right:

        st.subheader("Premature restorations")

        policy_chart(
            "premature_restoration_rate",
            "Premature restoration rate (%)",
            percent=True
        )

        st.subheader("Route completions")

        policy_chart(
            "completed_routes",
            "Completed routes"
        )

    st.subheader("Primary paired route progress analysis")

    data = paired[
        paired["metric"] == "route_progress"
    ].copy()

    data["Comparison"] = (
        data["proposed"].map(MODEL_LABELS) +
        " vs " +
        data["baseline"].map(MODEL_LABELS)
    )

    data["Difference"] = (
        data["mean_paired_difference"] * 100
    )

    data["Lower"] = data["ci_lower"] * 100

    data["Upper"] = data["ci_upper"] * 100

    labels = alt.Y(
        "Comparison:N",
        title=None
    )

    intervals = alt.Chart(data).mark_rule(
        strokeWidth=3
    ).encode(
        y=labels,
        x=alt.X(
            "Lower:Q",
            title="Paired difference (percentage points)"
        ),
        x2="Upper:Q"
    )

    points = alt.Chart(data).mark_point(
        filled=True,
        size=110,
        color="#2DD4BF"
    ).encode(
        y=labels,
        x="Difference:Q",
        tooltip=[
            "Comparison:N",
            "Difference:Q",
            "Lower:Q",
            "Upper:Q",
            "holm_adjusted_p:Q"
        ]
    )

    zero = alt.Chart(
        pd.DataFrame({"zero": [0]})
    ).mark_rule(
        color="#94a3b8",
        strokeDash=[5, 4]
    ).encode(
        x="zero:Q"
    )

    st.altair_chart(
        (intervals + points + zero).properties(
            height=200
        ),
        use_container_width=True
    )

    st.dataframe(
        data[[
            "Comparison",
            "Difference",
            "Lower",
            "Upper",
            "holm_adjusted_p"
        ]].round(5),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Intervals use route-level paired cluster "
        "bootstrapping. Secondary metrics are exploratory."
    )

elif page == "Simulation replay":

    @st.fragment(
        run_every=(
            0.5
            if st.session_state.get("replay_playing", False)
            else None
        )
    )
    def render_replay():

        st.title("Recorded CARLA simulation replay")

        st.info(
            "Replay of verified experimental telemetry. "
            "This is not a live CARLA connection."
        )

        route = st.selectbox(
            "Matched route",
            sorted(trials["scenario_id"].unique()),
            key="replay_route"
        )

        policy = st.selectbox(
            "Recovery policy",
            list(POLICY_LABELS),
            format_func=lambda value: POLICY_LABELS[value],
            key="replay_policy"
        )

        match = trials[
            (trials["scenario_id"] == route) &
            (trials["policy"] == policy)
        ]

        assert len(match) == 1

        entry = match.iloc[0]

        rows = load_trace(
            entry["trial_id"],
            entry["trace_sha256"]
        )

        if "replay_step" not in st.session_state:
            st.session_state["replay_step"] = 0

        playing = st.session_state.get(
            "replay_playing", False
        )

        controls = st.columns([1, 1, 1, 2])

        with controls[0]:

            if st.button(
                "Pause" if playing else "Play",
                key="play_pause",
                use_container_width=True
            ):

                st.session_state["replay_playing"] = not playing

                if not playing and st.session_state["replay_step"] == 599:
                    st.session_state["replay_step"] = 0

                st.rerun()

        def restart_replay():

            st.session_state["replay_step"] = 0
            st.session_state["replay_playing"] = False

        with controls[1]:

            st.button(
                "Restart",
                key="restart_replay",
                on_click=restart_replay,
                use_container_width=True
            )

        with controls[2]:

            st.metric(
                "Playback",
                "Playing" if playing else "Paused"
            )

        with controls[3]:

            playback_rate = st.select_slider(
                "Playback speed",
                options=[0.5, 1.0, 2.0, 4.0],
                value=1.0,
                format_func=lambda x: f"{x:g}x",
                key="playback_rate"
            )

        if playing:

            advance = max(
                1, round(5 * playback_rate)
            )

            st.session_state["replay_step"] = min(
                599,
                st.session_state["replay_step"] + advance
            )

            if st.session_state["replay_step"] == 599:

                st.session_state["replay_playing"] = False
                st.rerun()

        step = st.slider(
            "Recorded control frame",
            0,
            599,
            key="replay_step"
        )

        st.progress(
            (step + 1) / 600,
            text=f"Recorded frame {step + 1} of 600"
        )

        row = rows[step]

        response = row["response"]

        render_vehicle(
            replay_records(rows),
            step
        )

        columns = st.columns(4)

        columns[0].metric(
            "Control step",
            str(step)
        )

        columns[1].metric(
            "Speed",
            f'{row["speed_kmh"]:.2f} km/h'
        )

        columns[2].metric(
            "Route progress",
            f'{100*row["route_progress"]:.2f}%'
        )

        columns[3].metric(
            "Roundtrip latency",
            f'{row["roundtrip_latency_ms"]:.2f} ms'
        )

        st.caption(
            f'Map: {entry["map"]} · '
            f'Weather: {entry["weather"]} · '
            f'Fault family: {entry["fault_family"]}'
        )

        mode = row["actual_command_mode"]

        if mode in ["fallback", "collision_stop"]:

            st.error(
                "Vehicle command mode: " + mode.upper()
            )

        elif mode == "degraded":

            st.warning(
                "Vehicle command mode: DEGRADED"
            )

        else:

            st.success(
                "Vehicle command mode: " + mode.upper()
            )

        st.write(
            "Recovery supervisor state:",
            response["mode"].upper()
        )

        columns = st.columns(3)

        for index, sensor in enumerate(
            ["camera", "lidar", "radar"]
        ):

            with columns[index]:

                st.subheader(sensor.upper())

                if response["observed_faults"][index]:

                    st.error("Observed fault")

                elif response["quarantined"][index]:

                    st.warning("Healthy but withheld")

                else:

                    st.success("Trusted")

                risk = response["risk"][index]

                st.metric(
                    "Recurrence risk",
                    "Unavailable"
                    if risk is None
                    else f"{100*risk:.2f}%"
                )

                if risk is not None:

                    assert 0 <= risk <= 1

                    st.progress(
                        float(risk),
                        text="Recorded recurrence probability"
                    )

                else:

                    st.caption(
                        "Risk estimate unavailable at this frame."
                    )

                st.write(
                    "Injected failure:",
                    "Yes"
                    if sensor in row["injected_faults"]
                    else "No"
                )

                st.write(
                    "Restored this frame:",
                    "Yes"
                    if response["restored"][index]
                    else "No"
                )

        trace = pd.DataFrame([
            {
                "Step": item["step"],
                "Speed": item["speed_kmh"],
                "Camera": item["response"]["risk"][0],
                "LiDAR": item["response"]["risk"][1],
                "Radar": item["response"]["risk"][2]
            }
            for item in rows
        ])


        st.subheader("Vehicle speed telemetry")

        speed_chart = alt.Chart(trace).mark_area(
            color="#38BDF8",
            opacity=0.35,
            line={"color": "#38BDF8"}
        ).encode(
            x=alt.X("Step:Q", title="Control step"),
            y=alt.Y("Speed:Q", title="Speed (km/h)"),
            tooltip=["Step:Q", "Speed:Q"]
        )

        speed_cursor = alt.Chart(
            pd.DataFrame({"Step": [step]})
        ).mark_rule(
            color="#FBBF24",
            strokeWidth=2
        ).encode(x="Step:Q")

        st.altair_chart(
            (speed_chart + speed_cursor).properties(height=190),
            use_container_width=True
        )

        st.download_button(
            "Export selected trial telemetry",
            data=trace.to_csv(index=False),
            file_name=f'{entry["trial_id"]}_telemetry.csv',
            mime="text/csv",
            key="export_selected_trace"
        )

        st.subheader("Sensor recurrence risk timeline")

        risk_data = trace.melt(
            id_vars=["Step"],
            value_vars=["Camera", "LiDAR", "Radar"],
            var_name="Sensor",
            value_name="Risk"
        )

        series = alt.Chart(risk_data).mark_line().encode(
            x="Step:Q",
            y=alt.Y(
                "Risk:Q",
                scale=alt.Scale(domain=[0, 1])
            ),
            color="Sensor:N"
        )

        cursor = alt.Chart(
            pd.DataFrame({"Step": [step]})
        ).mark_rule(
            color="#d97706",
            strokeWidth=2
        ).encode(
            x="Step:Q"
        )

        st.altair_chart(
            (series + cursor).properties(
                height=250
            ),
            use_container_width=True
        )

        st.subheader("Matched route progress comparison")

        comparison = []

        for candidate in POLICY_LABELS:

            item = trials[
                (trials["scenario_id"] == route) &
                (trials["policy"] == candidate)
            ].iloc[0]

            other_rows = load_trace(
                item["trial_id"],
                item["trace_sha256"]
            )

            comparison.extend([
                {
                    "Step": item["step"],
                    "Route progress (%)":
                        item["route_progress"] * 100,
                    "Policy": POLICY_LABELS[candidate]
                }
                for item in other_rows
            ])

        chart = alt.Chart(
            pd.DataFrame(comparison)
        ).mark_line().encode(
            x="Step:Q",
            y="Route progress (%):Q",
            color="Policy:N"
        )

        st.altair_chart(
            (chart + cursor).properties(
                height=260
            ),
            use_container_width=True
        )

        with st.expander("Recorded frame evidence"):

            st.json(row)

    render_replay()

elif page == "Interactive fault lab":

    render_fault_lab(ROOT)

else:

    st.title("Research evidence and reproducibility")

    st.subheader("Independent experiment verification")

    st.json(verification)

    st.subheader("Limitations")

    st.markdown(
        "- Synthetic telemetry-level failures, rather than "
        "physical sensor malfunctions.\n"
        "- No real-world safety certification.\n"
        "- Original Dynamic Simplex could not be fully "
        "reproduced because required checkpoints were unavailable.\n"
        "- Proposed V3 does not establish universal superiority.\n"
        "- No post-test model or policy selection."
    )

    st.subheader("Export experimental evidence")

    files = [
        "vehicle_comparison.csv",
        "prediction_comparison.csv",
        "paired_vehicle_statistics.csv",
        "primary_prediction_bootstrap.csv",
        "restoration_rate_bootstrap.csv",
        "technical_failure_attempts.csv",
        "verification.json"
    ]

    for name in files:

        path = STATS / name

        st.download_button(
            label=name,
            data=path.read_bytes(),
            file_name=name,
            mime=(
                "application/json"
                if name.endswith(".json")
                else "text/csv"
            ),
            key="download_" + name
        )

st.divider()

st.caption(
    "Academic research prototype · "
    "Vignan's Lara Institute of Technology and Science"
)
