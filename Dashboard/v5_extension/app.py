
import json
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Results/v5_extension"
PUBLICATION = ROOT / "Documentation/v5_extension/publication"

TITLE = (
    "A Multi-Sensor Failure Prediction and "
    "Risk-Aware Recovery Framework for Autonomous Vehicles"
)

st.set_page_config(
    page_title="Autonomous Recovery V5 Extended",
    page_icon="🚘",
    layout="wide"
)

def load(path):
    return json.loads(path.read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def table(path):
    st.dataframe(
        pd.read_csv(path),
        use_container_width=True,
        hide_index=True
    )

live_dir = RESULTS / "reference_live_statistics"
novelty_dir = RESULTS / "final_novelty_assessment"

live = load(live_dir / "verification.json")
novelty = load(novelty_dir / "verification.json")

assert live["completed_implementation_step"] == 118
assert novelty["completed_implementation_step"] == 120

assert live["all_statistical_checks_passed"]
assert novelty["all_assessment_checks_passed"]

prediction_matches = []

for path in (ROOT / "Results/v5").rglob("verification.json"):
    data = load(path)

    if (
        data.get("completed_implementation_step") == "89E"
        and data.get("all_statistical_checks_passed")
    ):
        prediction_matches.append(path)

assert len(prediction_matches) == 1, (
    "Expected one Step 89E verification file: "
    + str(prediction_matches)
)

prediction_path = prediction_matches[0]
prediction = load(prediction_path)

assert abs(
    prediction["v5_average_precision"]
    - novelty["v5_average_precision"]
) < 1e-12

assert prediction["independent_predictive_superiority_supported"]

sources = [
    prediction_path,
    live_dir / "verification.json",
    live_dir / "policy_comparison.csv",
    live_dir / "paired_reference_statistics.csv",
    live_dir / "fault_family_comparison.csv",
    novelty_dir / "verification.json",
    novelty_dir / "final_limitation_status.csv",
    novelty_dir / "research_contribution_matrix.csv",
    novelty_dir / "research_claim_validation.csv",
]

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}
[data-testid="stMetric"] {
    background: rgba(100,130,160,0.08);
    border: 1px solid rgba(100,130,160,0.25);
    border-radius: 12px;
    padding: 16px;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🚘 Autonomous Recovery")
st.sidebar.caption("V5 Extended | Research analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Research overview",
        "Prediction analytics",
        "Live reference comparison",
        "Recovery and research limitations",
        "Research evidence"
    ]
)

st.sidebar.success("Archived research verification records loaded")

st.sidebar.warning(
    "Simulation-based research. "
    "Not certified for real-world deployment."
)

st.title("Autonomous Recovery V5 Extended")
st.subheader(TITLE)

if page == "Research overview":

    a, b, c, d = st.columns(4)

    a.metric(
        "V5 average precision",
        f'{prediction["v5_average_precision"]:.2%}',
        f'+{prediction["improvement_percentage_points"]:.2f} pp'
    )

    b.metric(
        "Independent prediction targets",
        f'{prediction["matched_prediction_targets"]:,}'
    )

    c.metric(
        "Reference comparison trials",
        live["independent_live_trials"]
    )

    d.metric(
        "Reviewed priority papers",
        f'{novelty["full_text_papers_reviewed"]}/20'
    )

    c1, c2 = st.columns(2)

    with c1:
        st.header("Independent prediction")

        chart = pd.DataFrame({
            "Average precision (%)": [
                100 * prediction["v4_average_precision"],
                100 * prediction["v5_average_precision"]
            ]
        }, index=["Frozen V4", "V5 combined"])

        st.bar_chart(chart)

    with c2:
        st.header("Closed-loop route progress")

        chart = pd.DataFrame({
            "Route progress (%)": [
                100 * live["v4_route_progress"],
                100 * live["reference_route_progress"]
            ]
        }, index=["Frozen V4", "Dynamic Simplex reference"])

        st.bar_chart(chart)

    st.header("Research conclusions")

    st.success(
        "V5 predictive improvement is supported by "
        "independent statistical evaluation."
    )

    st.warning(
        "Recovery availability remains unresolved. "
        "No optimized V5 recovery policy was approved."
    )

    st.info(
        "The Dynamic Simplex-inspired reference was "
        "implemented and evaluated independently. "
        "It is not the exact original system."
    )

    st.caption(
        "Prediction results concern V5. "
        "Live recovery results concern frozen V4."
    )

elif page == "Prediction analytics":

    st.header("Independent V5 prediction evaluation")

    a, b, c = st.columns(3)

    a.metric(
        "Independent parents",
        prediction["independent_parents"]
    )

    b.metric(
        "Derived fault episodes",
        prediction["derived_fault_episodes"]
    )

    c.metric(
        "Bootstrap replicates",
        prediction["bootstrap_replicates"]
    )

    chart = pd.DataFrame({
        "Average precision (%)": [
            100 * prediction["v4_average_precision"],
            100 * prediction["v5_average_precision"]
        ]
    }, index=["Frozen V4", "V5 combined"])

    st.bar_chart(chart)

    lo = 100 * prediction["primary_ci_lower"]
    hi = 100 * prediction["primary_ci_upper"]

    st.success(
        f'V5 improvement: '
        f'{prediction["improvement_percentage_points"]:.3f} pp. '
        f'Paired 95% confidence interval: '
        f'[{lo:.3f}, {hi:.3f}] pp.'
    )

    st.write(
        "Motion-qualified sensitivity improvement:",
        f'{prediction["motion_sensitivity_difference_pp"]:.3f} pp'
    )

    st.write(
        "Bootstrap unit:",
        prediction["bootstrap_unit"]
    )

    st.info(
        "Average precision measures predictive ranking, "
        "not classification accuracy or vehicle safety."
    )

    st.header("Fault-family generalization")

    family_path = prediction_path.parent / "domain_generalization.csv"

    family = pd.read_csv(family_path)

    st.dataframe(
        family,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Fault-family comparisons are descriptive. "
        "Universal superiority is not established."
    )

elif page == "Live reference comparison":

    st.header("Independent closed-loop CARLA evaluation")

    a, b, c, d = st.columns(4)

    a.metric("Live trials", live["independent_live_trials"])
    b.metric("Matched scenarios", live["matched_scenarios"])
    c.metric("Control steps", f'{live["control_steps"]:,}')
    d.metric("Geometry clusters", live["unique_geometry_clusters"])

    st.subheader("Policy performance")
    table(live_dir / "policy_comparison.csv")

    st.subheader("Primary route-progress comparison")

    chart = pd.DataFrame({
        "Mean route progress (%)": [
            100 * live["v4_route_progress"],
            100 * live["reference_route_progress"]
        ]
    }, index=["Frozen V4", "Dynamic Simplex reference"])

    st.bar_chart(chart)

    st.warning(
        f'Frozen V4 minus reference: '
        f'{live["primary_difference_pp"]:.3f} pp. '
        f'95% confidence interval: '
        f'[{live["primary_ci_lower_pp"]:.3f}, '
        f'{live["primary_ci_upper_pp"]:.3f}] pp.'
    )

    st.write(
        "Permutation p-value:",
        live["primary_permutation_p_value"]
    )

    st.write(live["primary_conclusion"])

    if live["v4_observed_safety_gate_passed"]:
        st.success("V4 passed the specified observed safety gate.")

    st.caption(
        "Observed safety is not formal safety certification. "
        "The reference is a labeled reimplementation, "
        "not the exact original Dynamic Simplex system."
    )

    st.subheader("Paired statistical comparisons")
    table(live_dir / "paired_reference_statistics.csv")

    st.subheader("Fault-family comparison")
    table(live_dir / "fault_family_comparison.csv")

elif page == "Recovery and research limitations":

    st.header("Recovery optimization and limitations")

    st.warning(
        "Recovery availability remains unresolved. "
        "Independent optimized V5 live superiority "
        "has not been established."
    )

    st.subheader("Final limitation assessment")
    table(novelty_dir / "final_limitation_status.csv")

    st.subheader("Research contribution matrix")
    table(novelty_dir / "research_contribution_matrix.csv")

    st.subheader("Scientific claim validation")
    table(novelty_dir / "research_claim_validation.csv")

    st.header("Literature review")

    a, b = st.columns(2)

    a.metric(
        "Full-text papers reviewed",
        novelty["full_text_papers_reviewed"]
    )

    b.metric(
        "Pending full-text reviews",
        novelty["remaining_full_text_reviews"]
    )

    st.progress(novelty["literature_coverage_percent"] / 100)

    st.info(
        "Novelty assessment remains provisional. "
        "Global research novelty is not verified."
    )

elif page == "Research evidence":

    st.header("Research project")
    st.write("Vignan's Lara Institute of Technology and Science")
    st.info("The unpublished manuscript is not included in the public research repository.")

    st.header("Research evidence")

    st.dataframe(
        pd.DataFrame([
            {
                "Source": str(path.relative_to(ROOT)),
                "SHA-256": digest(path)
            }
            for path in sources
        ]),
        use_container_width=True,
        hide_index=True
    )

    st.success("Research evidence file hashes displayed.")

    st.warning(
        "Conference submission is not yet approved. "
        "No real-world safety certification is claimed."
    )
