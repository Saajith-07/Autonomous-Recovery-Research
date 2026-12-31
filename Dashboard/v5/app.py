import json
import hashlib

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]

DASHBOARD = ROOT / "Results/v5/dashboard"

st.set_page_config(
    page_title="Autonomous Recovery V5",
    page_icon="🚘",
    layout="wide"
)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


manifest = json.loads(
    (DASHBOARD / "source_manifest.json").read_text()
)

for item in manifest.values():

    path = ROOT / item["path"]

    if not path.exists() or sha(path) != item["sha256"]:

        st.error(
            "Research evidence verification failed: "
            + item["path"]
        )

        st.stop()


def source(name):

    return ROOT / manifest[name]["path"]


def read_json(name):

    return json.loads(
        source(name).read_text()
    )


@st.cache_data
def read_csv(path, checksum):

    return pd.read_csv(path)


def table(name):

    return read_csv(
        str(source(name)),
        manifest[name]["sha256"]
    )


prediction = read_json("prediction")
assessment = read_json("assessment")
recovery = read_json("recovery")
novelty = read_json("novelty")
literature = read_json("literature")
live = read_json("live")

v5_ap = assessment["v5_average_precision"] * 100
v4_ap = assessment["v4_average_precision"] * 100

short_ap = (
    v5_ap - prediction["v5_vs_short_difference_pp"]
)

gain = assessment["v5_vs_v4_gain_pp"]

ci_lower = assessment["v5_vs_v4_ci_lower"] * 100

ci_upper = assessment["v5_vs_v4_ci_upper"] * 100

COLORS = [
    "#8492a6",
    "#60a5fa",
    "#2dd4bf"
]


def comparison_chart(
    names,
    values,
    axis_title,
    ceiling=100
):

    frame = pd.DataFrame({
        "Model": names,
        "Value": values
    })

    bars = alt.Chart(frame).mark_bar(
        cornerRadiusTopRight=5,
        cornerRadiusBottomRight=5,
        size=30
    ).encode(
        y=alt.Y(
            "Model:N",
            sort=names,
            title=None
        ),
        x=alt.X(
            "Value:Q",
            title=axis_title,
            scale=alt.Scale(
                domain=[0, ceiling]
            )
        ),
        color=alt.Color(
            "Model:N",
            scale=alt.Scale(
                domain=names,
                range=COLORS[:len(names)]
            ),
            legend=None
        ),
        tooltip=[
            alt.Tooltip("Model:N"),
            alt.Tooltip("Value:Q", format=".2f")
        ]
    )

    labels = bars.mark_text(
        align="left",
        dx=7,
        color="#94a3b8"
    ).encode(
        text=alt.Text("Value:Q", format=".2f")
    )

    st.altair_chart(
        (bars + labels).properties(
            height=160
        ),
        use_container_width=True
    )


def prediction_chart():

    comparison_chart(
        ["Short-history", "V4", "V5"],
        [short_ap, v4_ap, v5_ap],
        "Average precision (%)"
    )


def confidence_chart():

    frame = pd.DataFrame([{
        "comparison": "V5 versus V4",
        "lower": ci_lower,
        "upper": ci_upper,
        "estimate": gain
    }])

    interval = alt.Chart(frame).mark_rule(
        strokeWidth=4,
        color="#2dd4bf"
    ).encode(
        y=alt.Y("comparison:N", title=None),
        x=alt.X(
            "lower:Q",
            title="Average precision difference (pp)",
            scale=alt.Scale(
                domain=[
                    min(0, ci_lower) - 0.3,
                    ci_upper + 0.5
                ]
            )
        ),
        x2="upper:Q"
    )

    point = alt.Chart(frame).mark_point(
        filled=True,
        size=160,
        color="#2dd4bf"
    ).encode(
        y="comparison:N",
        x="estimate:Q",
        tooltip=[
            alt.Tooltip("estimate:Q", format=".3f"),
            alt.Tooltip("lower:Q", format=".3f"),
            alt.Tooltip("upper:Q", format=".3f")
        ]
    )

    zero = alt.Chart(
        pd.DataFrame({"zero": [0]})
    ).mark_rule(
        strokeDash=[5, 4],
        color="#8492a6"
    ).encode(
        x="zero:Q"
    )

    st.altair_chart(
        (interval + point + zero).properties(
            height=100
        ),
        use_container_width=True
    )


st.sidebar.title("🚘 Autonomous Recovery")

st.sidebar.caption(
    "V5 · Offline research analytics"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Research overview",
        "Prediction analytics",
        "Recovery analytics",
        "Literature and novelty",
        "Research evidence"
    ]
)

st.sidebar.divider()

st.sidebar.success(
    "Research source integrity verified"
)

st.sidebar.warning(
    "Simulation-based research. "
    "Not certified for real-world deployment."
)

st.sidebar.caption(
    "Existing V3 interactive fault lab and simulation "
    "replay remain available in the V3 dashboard."
)


if page == "Research overview":

    st.title("Autonomous Recovery V5")

    st.markdown(
        "### A Multi-Sensor Failure Prediction and "
        "Risk-Aware Recovery Framework for "
        "Autonomous Vehicles"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "V5 Average Precision",
        f"{v5_ap:.2f}%",
        f"+{gain:.2f} pp vs V4"
    )

    b.metric(
        "Independent prediction targets",
        f"{assessment['independent_prediction_targets']:,}"
    )

    c.metric(
        "Live vehicle trials (V4)",
        recovery["independent_live_trials_reviewed"]
    )

    d.metric(
        "Offline recovery replays",
        f"{recovery['v5_offline_recovery_replays_reviewed']:,}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Independent prediction performance")

        prediction_chart()

        st.caption(
            "Short-history comparison is exploratory. "
            "V5 versus V4 is the primary comparison."
        )

    with right:

        st.subheader("Live route progress")

        comparison_chart(
            ["Short-history", "V4"],
            [
                recovery["baseline_route_progress"] * 100,
                recovery["v4_route_progress"] * 100
            ],
            "Mean route progress (%)"
        )

        st.caption(
            "Matched live V4 evaluation. "
            "No V5 live superiority result is available."
        )

    st.subheader("Research conclusions")

    st.success(
        "V5 predictive improvement over frozen V4 "
        "is supported by independent statistical evaluation."
    )

    st.warning(
        "Recovery availability remains unresolved. "
        "No new V5 recovery configuration passed "
        "every acceptance constraint."
    )

    st.info(
        "The original Dynamic Simplex implementation "
        "was not reproduced. Global novelty remains provisional."
    )


elif page == "Prediction analytics":

    st.title("Prediction Analytics")

    a, b, c = st.columns(3)

    a.metric(
        "V5 Average Precision",
        f"{v5_ap:.2f}%"
    )

    b.metric(
        "V4 Average Precision",
        f"{v4_ap:.2f}%"
    )

    c.metric(
        "Paired improvement",
        f"+{gain:.2f} pp"
    )

    prediction_chart()

    st.subheader("Primary paired confidence interval")

    confidence_chart()

    st.success(
        f"95% interval: +{ci_lower:.2f} to "
        f"+{ci_upper:.2f} percentage points"
    )

    st.caption(
        "Paired bootstrap at independent parent level; "
        "the interval excludes zero."
    )

    st.subheader("Fault-family generalization")

    domains = table("domains")

    families = domains[
        domains["domain"] == "fault_family"
    ].copy()

    assert not families.empty

    options = [
        "All fault families",
        *sorted(families["group"].unique().tolist())
    ]

    selected = st.selectbox(
        "Fault family",
        options
    )

    if selected != "All fault families":

        families = families[
            families["group"] == selected
        ]

    chart_data = families[
        [
            "group",
            "short_history_ap",
            "v4_ap",
            "v5_ap"
        ]
    ].melt(
        id_vars="group",
        var_name="model",
        value_name="ap"
    )

    chart_data["ap"] *= 100

    chart_data["model"] = chart_data["model"].map({
        "short_history_ap": "Short-history",
        "v4_ap": "V4",
        "v5_ap": "V5"
    })

    chart = alt.Chart(
        chart_data
    ).mark_bar(
        cornerRadiusTopLeft=3,
        cornerRadiusTopRight=3
    ).encode(
        x=alt.X(
            "group:N",
            title="Fault family",
            axis=alt.Axis(labelAngle=-20)
        ),
        xOffset="model:N",
        y=alt.Y(
            "ap:Q",
            title="Average precision (%)",
            scale=alt.Scale(domain=[0, 100])
        ),
        color=alt.Color(
            "model:N",
            scale=alt.Scale(
                domain=["Short-history", "V4", "V5"],
                range=COLORS
            )
        ),
        tooltip=[
            alt.Tooltip("group:N"),
            alt.Tooltip("model:N"),
            alt.Tooltip("ap:Q", format=".2f")
        ]
    ).properties(height=350)

    st.altair_chart(
        chart,
        use_container_width=True
    )

    st.dataframe(
        families,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Fault-family results are descriptive, "
        "not simultaneous inferential comparisons. "
        "Improvement over V4 was observed in three "
        "of four evaluated families."
    )


elif page == "Recovery analytics":

    st.title("Recovery Analytics")

    st.subheader("Independent live vehicle evaluation")

    a, b, c = st.columns(3)

    a.metric(
        "Completed trials",
        recovery["independent_live_trials_reviewed"]
    )

    b.metric(
        "Matched scenarios",
        recovery["matched_live_scenarios"]
    )

    c.metric(
        "Control steps",
        f"{recovery['live_control_steps']:,}"
    )

    comparison_chart(
        ["Short-history", "V4"],
        [
            recovery["baseline_route_progress"] * 100,
            recovery["v4_route_progress"] * 100
        ],
        "Mean route progress (%)"
    )

    st.error(
        "V4 route progress was lower than "
        "the short-history baseline by "
        f"{abs(recovery['v4_route_progress_difference_pp']):.2f} "
        "percentage points."
    )

    st.caption(
        "Paired live confidence interval: "
        f"{live['primary_ci_lower'] * 100:.2f} to "
        f"{live['primary_ci_upper'] * 100:.2f} pp."
    )

    st.divider()

    st.subheader("V5 offline recovery development")

    a, b, c = st.columns(3)

    a.metric(
        "Recovery replays",
        f"{recovery['v5_offline_recovery_replays_reviewed']:,}"
    )

    b.metric(
        "New configurations",
        recovery["v5_recovery_configurations_reviewed"]
    )

    c.metric(
        "Feasible configurations",
        recovery["feasible_v5_recovery_configurations"]
    )

    st.warning(
        "Retained recovery policy: frozen V4. "
        "No V5 recovery policy is approved "
        "for deployment."
    )

    st.dataframe(
        table("recovery_metrics"),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Remaining recovery limitations")

    st.dataframe(
        table("recovery_limitations"),
        use_container_width=True,
        hide_index=True
    )


elif page == "Literature and novelty":

    st.title("Literature and Research Novelty")

    a, b, c = st.columns(3)

    a.metric(
        "Priority papers",
        literature["priority_papers"]
    )

    b.metric(
        "Full-text papers reviewed",
        literature["full_text_papers_reviewed"]
    )

    c.metric(
        "Remaining full-text reviews",
        literature["remaining_full_text_reviews"]
    )

    st.progress(
        literature["literature_coverage_percent"] / 100
    )

    st.caption(
        "Full-text coverage of priority shortlist: "
        f"{literature['literature_coverage_percent']:.0f}%"
    )

    st.subheader("Reviewed literature")

    papers = table("reviewed_papers")

    st.dataframe(
        papers[
            [
                "review_id",
                "title",
                "year",
                "doi",
                "methodology",
                "source_sections"
            ]
        ],
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Candidate research contributions")

    st.dataframe(
        table("contributions"),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Scientific claim register")

    st.dataframe(
        table("claims"),
        hide_index=True,
        use_container_width=True
    )

    st.warning(
        "Global novelty is not established. "
        "The literature assessment remains provisional."
    )


elif page == "Research evidence":

    st.title("Research Evidence")

    st.success(
        "All loaded source files match "
        "their recorded SHA-256 checksums."
    )

    evidence = pd.DataFrame([
        {
            "Evidence": name,
            "Source": item["path"],
            "SHA-256": item["sha256"]
        }
        for name, item in manifest.items()
    ])

    st.dataframe(
        evidence,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download source integrity register",
        data=evidence.to_csv(index=False),
        file_name="v5_source_integrity_register.csv",
        mime="text/csv"
    )

    downloadable = [
        name for name, item in manifest.items()
        if item["path"].endswith(".csv")
    ]

    selected = st.selectbox(
        "Select research evidence",
        downloadable
    )

    selected_path = source(selected)

    st.download_button(
        "Download selected evidence",
        data=selected_path.read_bytes(),
        file_name=selected_path.name,
        mime="text/csv"
    )

    st.info(
        "This dashboard reads existing research evidence. "
        "It does not execute models, run CARLA, "
        "or change experimental results."
    )


st.divider()

st.caption(
    "Academic research prototype · "
    "Vignan's Lara Institute of Technology and Science · "
    "Simulation-based experimental evidence"
)
