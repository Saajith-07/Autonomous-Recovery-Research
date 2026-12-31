import ast
import csv
import hashlib
import json
import os
import subprocess
import sys
import time

from pathlib import Path

import joblib
import numpy as np

ROOT = Path.cwd()

for folder in [
    "Scripts",
    "Scripts/v3",
    "Scripts/v4",
    "Scripts/v5"
]:

    sys.path.insert(
        0, str(ROOT / folder)
    )

from streaming_hazard import StreamingHazard

from recurrence_hazard_features import (
    encode_features,
    feature_names
)

from recurrence_memory import observable_faults

from risk_calibration import apply_calibration

from recovery_supervisor import RecoverySupervisor

OUT = ROOT / "Results/v5/live_integration"

checkpoint = joblib.load(
    ROOT / "Models/v4/selected_predictor.joblib"
)

model = checkpoint["model"]

assert checkpoint["variant"] == "target_cross"

assert checkpoint["feature_names"] == feature_names(
    "target_cross"
)

assert len(checkpoint["feature_names"]) == 69

calibrator = json.loads(
    (
        ROOT / "Models/v4/calibration.json"
    ).read_text()
)

frozen = json.loads(
    (
        ROOT / "Configs/v4/frozen_recovery_policy.json"
    ).read_text()
)

parameters = frozen["configuration"]["parameters"]

results = []


def verify_episode(name, x):

    x = np.asarray(x, dtype=np.float32)

    n = len(x)

    t = np.repeat(np.arange(59, n), 3)

    s = np.tile(np.arange(3), n - 59)

    reference = encode_features(
        x, t, s, "target_cross"
    )

    streaming = StreamingHazard()

    collected = []
    latency = []

    for frame in x:

        start = time.perf_counter()

        features = streaming.update(frame)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        if features is not None:

            collected.append(features)
            latency.append(elapsed)

    actual = np.concatenate(collected)

    np.testing.assert_allclose(
        actual,
        reference,
        rtol=1e-6,
        atol=1e-6
    )

    reference_raw = model.predict_proba(
        reference
    )[:, 1]

    actual_raw = model.predict_proba(
        actual
    )[:, 1]

    np.testing.assert_allclose(
        reference_raw,
        actual_raw,
        atol=1e-12,
        rtol=0
    )

    p1 = apply_calibration(
        reference_raw, calibrator
    )

    p2 = apply_calibration(
        actual_raw, calibrator
    )

    np.testing.assert_allclose(
        p1, p2,
        atol=1e-12, rtol=0
    )

    result = {
        "episode": name,
        "frames": n,
        "prediction_targets": len(t),
        "maximum_feature_difference": float(
            np.max(np.abs(actual-reference))
        ),
        "maximum_probability_difference": float(
            np.max(np.abs(p1-p2))
        ),
        "mean_feature_latency_ms": float(
            np.mean(latency)
        ),
        "p95_feature_latency_ms": float(
            np.percentile(latency, 95)
        )
    }

    results.append(result)

    print("[PASS]", json.dumps(result))


print("===== SYNTHETIC MEMORY AND RECURRENCE TEST =====")

rng = np.random.default_rng(801)

x = rng.normal(
    0, 0.5, size=(900, 3, 5)
).astype(np.float32)

x[:, :, 0] = 1
x[:, :, 3] = 1

for sensor in range(3):

    for start in range(
        65 + sensor * 12,
        800,
        23 + sensor * 4
    ):

        x[start:start + 5, sensor, :4] = 0

verify_episode("synthetic_boundary", x)


print("===== RECORDED DEVELOPMENT EPISODES =====")

manifest = (
    ROOT
    / "Datasets/processed/research_dataset"
    / "dataset_manifest.csv"
)

with manifest.open() as stream:

    rows = list(csv.DictReader(stream))

scenarios = set()

for row in rows:

    if row["split"] != "validation":
        continue

    scenario = row["scenario"]

    if scenario in scenarios:
        continue

    path = ROOT / row["observation_path"]

    with np.load(path, allow_pickle=False) as data:

        x = data["x"].copy()

    verify_episode(
        row["episode_id"], x
    )

    scenarios.add(scenario)

    if len(scenarios) == 6:
        break

assert len(scenarios) == 6


print("===== LIVE WORKER PROTOCOL TEST =====")

messages = []

for step in range(240):

    sensors = {}

    for i, name in enumerate(
        ["camera", "lidar", "radar"]
    ):

        failed = (
            80 <= step < 100
            or 150 <= step < 170
        ) and i < 2

        sensors[name] = {
            "received": int(not failed),
            "finite": not failed,
            "raw_bytes": 0 if failed else 16000,
            "quality": None if failed else 100.0
        }

    messages.append({
        "step": step,
        "speed_kmh": 12.0,
        "sensors": sensors
    })

environment = os.environ.copy()

environment["PAIR_POLICY"] = "proposed_v4"

payload = "\n".join(
    json.dumps(message)
    for message in messages
)

payload += '\n{"command":"shutdown"}\n'

process = subprocess.run(
    [
        sys.executable,
        "-u",
        "Scripts/v5/vehicle_recovery_worker.py"
    ],
    input=payload,
    capture_output=True,
    text=True,
    timeout=180,
    env=environment,
    cwd=ROOT
)

assert process.returncode == 0, process.stderr

responses = [
    json.loads(line)
    for line in process.stdout.splitlines()
]

assert responses[0]["status"] == "ready"

assert responses[0]["policy"] == parameters

assert responses[-1]["status"] == "stopped"

steps = responses[1:-1]

assert len(steps) == 240

assert all(
    row["status"] == "ok"
    for row in steps
), responses

observations = np.asarray([
    row["normalized_observation"]
    for row in steps
], dtype=np.float32)

t = np.repeat(np.arange(59, len(steps)), 3)

s = np.tile(np.arange(3), len(steps) - 59)

reference = encode_features(
    observations, t, s, "target_cross"
)

raw = model.predict_proba(
    reference
)[:, 1]

expected_risk = apply_calibration(
    raw, calibrator
).reshape(-1, 3)

worker_risk = np.asarray([
    row["risk"]
    for row in steps[59:]
])

np.testing.assert_allclose(
    expected_risk,
    worker_risk,
    atol=1e-12,
    rtol=0
)

supervisor = RecoverySupervisor(**parameters)

faults = observable_faults(observations)

for i, row in enumerate(steps):

    p = np.full(3, np.nan)

    if i >= 59:

        p = expected_risk[i-59]

    reference_decision = supervisor.step(
        faults[i], p
    )

    assert reference_decision["mode"] == row["mode"]

    np.testing.assert_array_equal(
        reference_decision["quarantined"],
        row["quarantined"]
    )

    np.testing.assert_array_equal(
        reference_decision["restored"],
        row["restored"]
    )

print("[PASS] 240 worker requests verified")
print("[PASS] Risk scores match frozen batch predictor")
print("[PASS] Recovery decisions match original supervisor")
print("[PASS] Two multi-sensor failure intervals exercised")


print("===== PROTECTED ARTIFACT VERIFICATION =====")

for file in [
    "Results/v4/protocol/protected_artifacts.json",
    "Results/v4/independent_protocol/frozen_artifacts.json"
]:

    records = json.loads(
        (ROOT / file).read_text()
    )

    for relative, expected in records.items():

        path = ROOT / relative

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert digest == expected, relative

    print(
        "[PASS]",
        len(records),
        "protected artifacts"
    )


files = [
    "Scripts/v5/streaming_hazard.py",
    "Scripts/v5/vehicle_recovery_worker.py",
    "Scripts/v5/vehicle_episode.py",
    "Scripts/v5/verify_live_integration.py"
]

hashes = {}

for relative in files:

    path = ROOT / relative

    ast.parse(path.read_text())

    hashes[relative] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

(OUT / "implementation_hashes.json").write_text(
    json.dumps(hashes, indent=2)
)

(OUT / "streaming_equivalence.json").write_text(
    json.dumps(results, indent=2)
)

verification = {
    "completed_implementation_step": 80,
    "predictor": "v4_target_cross",
    "feature_count": 69,
    "synthetic_boundary_tests": 1,
    "recorded_development_scenarios": len(scenarios),
    "equivalent_prediction_targets": sum(
        item["prediction_targets"]
        for item in results
    ),
    "worker_protocol_requests_verified": len(steps),
    "maximum_probability_difference": max(
        item["maximum_probability_difference"]
        for item in results
    ),
    "mean_worker_latency_ms": float(
        np.mean([
            row["worker_latency_ms"]
            for row in steps[59:]
        ])
    ),
    "frozen_predictor_preserved": True,
    "frozen_recovery_policy_preserved": True,
    "independent_test_used_for_development": False,
    "carla_live_experiments_completed": False,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(verification, indent=4)
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 80 COMPLETED SUCCESSFULLY")
print("=" * 65)

