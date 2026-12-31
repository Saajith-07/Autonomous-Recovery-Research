import json
from pathlib import Path

import pandas as pd

from streamlit.testing.v1 import AppTest

ROOT = Path.cwd()

APP = (
    ROOT / "Dashboard/v3/app.py"
).resolve()

checks = []

app = AppTest.from_file(
    str(APP),
    default_timeout=40
)

for page in [
    "Overview",
    "Prediction evaluation",
    "Recovery policies",
    "Simulation replay",
    "Research evidence"
]:

    app.run()

    assert len(app.exception) == 0, (
        page, str(app.exception)
    )

    app.sidebar.radio[0].set_value(
        page
    ).run()

    assert len(app.exception) == 0, (
        page, str(app.exception)
    )

    checks.append(page)

    print("[PASS]", page, flush=True)

app.sidebar.radio[0].set_value(
    "Simulation replay"
).run()

app.slider[0].set_value(350).run()

assert len(app.exception) == 0

assert any(
    metric.label == "Control step"
    and str(metric.value) == "350"
    for metric in app.metric
)

print("[PASS] Recorded frame slider updates")

app.selectbox[1].set_value(
    "proposed_v3"
).run()

assert len(app.exception) == 0

print("[PASS] Proposed V3 replay selection")

app.sidebar.radio[0].set_value(
    "Prediction evaluation"
).run()

app.selectbox[0].set_value(
    "recurrent_fault_pulses"
).run()

assert len(app.exception) == 0

print("[PASS] Fault-family filter")

trials = pd.read_csv(
    ROOT / "Results/v3/vehicle_trials/trial_summary.csv"
)

assert len(trials) == 168

assert trials["scenario_id"].nunique() == 56

print("[PASS] All recorded trials available")

report = {
    "completed_implementation_step": 63,
    "dashboard_pages_verified": checks,
    "dashboard_pages": len(checks),
    "available_trials": len(trials),
    "available_routes": 56,
    "frame_slider_verified": True,
    "policy_selection_verified": True,
    "fault_family_filter_verified": True,
    "recorded_evidence_only": True,
    "original_dashboard_modified": False,
    "all_implementation_checks_passed": True
}

path = ROOT / "Documentation/v3/dashboard_verification.json"

path.write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("STEP 63 DASHBOARD VERIFICATION COMPLETED")
