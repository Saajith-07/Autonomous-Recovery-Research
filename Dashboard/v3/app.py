import json
import hashlib
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

LIVE = ROOT / "Results/v3/vehicle_trials"

STATS = ROOT / "Results/v3/statistical_analysis"

st.set_page_config(
    page_title="Autonomous Recovery | Research Dashboard",
    page_icon="🚘",
    layout="wide"
)

COLORS = {
    "short_history": "#64748b",
    "proposed_v1": "#3975c6",
    "proposed_v3": "#008e76"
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


st.sidebar.title("Autonomous Recovery")

st.sidebar.caption(
    "V3 · Experimental research dashboard"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Prediction evaluation",
        "Recovery policies",
        "Simulation replay",
        "Research evidence"
    ],
    key="navigation"
)

st.sidebar.divider()

st.sidebar.success(
    "168 of 168 independent trials verified"
)

st.sidebar.caption(
    "Offline analysis of recorded CARLA 0.9.10 telemetry."
)

if page == "Overview":

    st.title("Independent research results")

    st.caption(
        'A Multi-Sensor Failure Prediction and Risk-Aware Recovery Framework for Autonomous Vehicles'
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
            alt.value("#008e76"),
            alt.value("#6685af")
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
        color="#b45309",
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
        color="#008e76"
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

    step = st.slider(
        "Recorded control frame",
        0,
        599,
        0,
        key="replay_step"
    )

    row = rows[step]

    response = row["response"]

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
