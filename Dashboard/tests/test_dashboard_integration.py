import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from streamlit.testing.v1 import AppTest

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Dashboard"))

from live_trace_reader import read_trace

checks = []

def passed(name):
    checks.append(name)
    print("[PASS]", name, flush=True)

def inspect_errors(app):
    assert len(app.exception) == 0, [
        str(error.value) for error in app.exception
    ]

    unexpected = [
        str(error.value)
        for error in app.error
        if any(
            term in str(error.value).lower()
            for term in [
                "worker failed", "traceback",
                "no such file", "module not found",
                "prediction failed"
            ]
        )
    ]

    assert not unexpected, unexpected

print("===== RESEARCH PACKAGE INTEGRITY =====")

archive = Path(
    "/mnt/a/Autonomous_Recovery_Research/"
    "Final_Deliverables/20261223_234632/"
    "Autonomous_Recovery_Research_Final.zip"
)

expected = (
    "3463d9f3002cc4adaf0d7767b674f846d"
    "fb514d9cbb7e1fda957087799cd7e1c"
)

assert archive.is_file()

assert hashlib.sha256(
    archive.read_bytes()
).hexdigest() == expected

passed("Original Step 36 research ZIP unchanged")

print("===== DATA AND MODEL VERIFICATION =====")

manifest = pd.read_csv(
    "Datasets/processed/research_dataset/dataset_manifest.csv"
)

validation = manifest[
    (manifest["split"] == "validation") &
    (manifest["scenario"] != "healthy")
]

assert len(validation) == 40

passed("All 40 recorded validation fault episodes available")

model_output = json.loads(
    Path("Dashboard/tests/model_test_output.json").read_text()
)

assert len(model_output["records"]) > 0

passed("Trained-model inference evidence available")

print("===== MAIN DASHBOARD =====")

app = AppTest.from_file(
    str(ROOT / "Dashboard/app.py"), default_timeout=180
).run()

inspect_errors(app)

expected_tabs = [
    "Experiment Overview",
    "Recovery Performance",
    "Research Evidence",
    "Intelligent Sensor Monitor"
]

labels = [tab.label for tab in app.tabs]

for label in expected_tabs:
    assert label in labels, label

passed("All four main dashboard tabs render")

episode = next(
    widget for widget in app.selectbox
    if widget.label == "Select recorded fault episode"
)

choices = episode.options

assert len(choices) == 40

actual_episode = next(
    name for name in choices
    if "recurrent_failure" in name
)

episode.set_value(actual_episode).run(timeout=180)

inspect_errors(app)

passed("Recurrent-fault episode selection works")

print("===== INTERACTIVE FAULT INJECTION =====")

fault = AppTest.from_file(
    str(ROOT / "Dashboard/pages/39_Interactive_Fault_Injection.py"),
    default_timeout=180
).run()

inspect_errors(fault)

next(
    widget for widget in fault.multiselect
    if widget.label == "Sensors to fail"
).set_value(["camera", "lidar"])

next(
    button for button in fault.button
    if button.label == "Run Fault Experiment"
).click()

fault.run(timeout=180)

inspect_errors(fault)

metrics = {
    metric.label: metric.value
    for metric in fault.metric
}

assert str(
    metrics["Injected sensor-frames"]
) == "80", metrics

passed("Actual multi-sensor fault experiment runs from UI")

print("===== LIVE CARLA MONITOR =====")

live = AppTest.from_file(
    str(ROOT / "Dashboard/pages/40_Live_CARLA_Monitor.py"),
    default_timeout=180
).run()

inspect_errors(live)

success_messages = [
    str(message.value) for message in live.success
]

assert any(
    "Simulation completed and verified" in message
    for message in success_messages
), success_messages

passed("Live monitor renders verified completed run")

print("===== SIMULATION REPLAY =====")

replay = AppTest.from_file(
    str(ROOT / "Dashboard/pages/41_Simulation_Replay.py"),
    default_timeout=180
).run()

inspect_errors(replay)

slider = next(
    widget for widget in replay.slider
    if widget.label == "Recorded simulation frame"
)

slider.set_value(155).run(timeout=180)

inspect_errors(replay)

metrics = {
    metric.label: metric.value
    for metric in replay.metric
}

assert metrics["Operating mode"] == "FALLBACK", metrics

passed("Replay correctly displays fallback at frame 155")

next(
    button for button in replay.button
    if button.label == "Restart"
).click().run(timeout=180)

inspect_errors(replay)

slider = next(
    widget for widget in replay.slider
    if widget.label == "Recorded simulation frame"
)

assert slider.value == 0

passed("Replay restart resets simulation frame")

report = {
    "automated_checks_passed": len(checks),
    "checks": checks,
    "original_research_archive_verified": True,
    "timed_playback_requires_manual_review": True,
    "all_automated_checks_passed": True
}

Path(
    "Documentation/dashboard/integration_verification.json"
).write_text(json.dumps(report, indent=2))

print("=" * 60)
print("TOTAL DASHBOARD CHECKS PASSED:", len(checks))
print("STEP 42 DASHBOARD INTEGRATION TESTS PASSED")
print("=" * 60)
