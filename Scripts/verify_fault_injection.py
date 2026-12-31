import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(
    "Datasets/raw/moving_pilot/"
    "20261223_223640_892572/sensor_telemetry.csv"
)

OUTPUT = Path("Datasets/processed/fault_pilot")
OUTPUT.mkdir(parents=True, exist_ok=True)

SENSORS = ["camera", "lidar", "radar"]

SCENARIOS = [
    "healthy",
    "temporary_dropout",
    "intermittent_failure",
    "progressive_degradation",
    "recurrent_failure",
    "correlated_multi_sensor_failure"
]

HISTORY = 60
HORIZON = 20
RECOVERY = 5

print("=" * 65)
print("SENSOR FAULT INJECTION AND RECURRENCE VERIFICATION")
print("=" * 65)

assert SOURCE.is_file(), "Original dataset not found"

original_hash = hashlib.sha256(
    SOURCE.read_bytes()
).hexdigest()

data = pd.read_csv(SOURCE).sort_values(
    "step"
).reset_index(drop=True)

N = len(data)

assert N == 200
assert data["step"].tolist() == list(range(N))
assert data["injected_fault"].eq(0).all()

for sensor in SENSORS:
    assert data[sensor + "_received"].eq(1).all()
    assert data[sensor + "_finite"].eq(1).all()

print("[PASS] Genuine moving-vehicle source dataset")
print("Source frames:", N)
print("Source SHA256:", original_hash)

def make_fault_schedule(scenario):

    schedule = {
        sensor: {
            "severity": np.zeros(N, dtype=float),
            "mode": np.full(N, "none", dtype=object)
        }
        for sensor in SENSORS
    }

    def dropout(sensor, start, end):
        schedule[sensor]["severity"][start:end] = 1.0
        schedule[sensor]["mode"][start:end] = "dropout"

    if scenario == "temporary_dropout":

        dropout("camera", 70, 90)

    elif scenario == "intermittent_failure":

        for start in [65, 78, 91, 104, 117, 130]:
            dropout("lidar", start, start + 3)

    elif scenario == "progressive_degradation":

        schedule["camera"]["severity"][65:85] = (
            np.linspace(0.05, 1.0, 20)
        )

        schedule["camera"]["severity"][85:95] = (
            np.linspace(1.0, 0.05, 10)
        )

        schedule["camera"]["mode"][65:95] = (
            "degradation"
        )

    elif scenario == "recurrent_failure":

        for start, end in [
            (65, 75),
            (90, 100),
            (135, 145)
        ]:
            dropout("radar", start, end)

    elif scenario == "correlated_multi_sensor_failure":

        for sensor in SENSORS:

            dropout(sensor, 70, 80)
            dropout(sensor, 95, 107)
            dropout(sensor, 135, 142)

    return schedule

def create_recurrence_labels(active):

    onset = active & ~np.concatenate(
        ([False], active[:-1])
    )

    eligible = np.zeros(N, dtype=bool)
    target = np.full(N, np.nan)

    seen_failure = False
    healthy_streak = 0

    for i in range(N):

        if active[i]:
            seen_failure = True
            healthy_streak = 0
        else:
            healthy_streak += 1

        eligible[i] = (
            seen_failure
            and not active[i]
            and healthy_streak >= RECOVERY
            and i >= HISTORY - 1
            and i + HORIZON < N
        )

        if eligible[i]:

            future_onsets = onset[
                i + 1 : i + HORIZON + 1
            ]

            target[i] = int(future_onsets.any())

    return onset, eligible, target

observation_rows = []
truth_rows = []

for scenario in SCENARIOS:

    print("\nGenerating:", scenario)

    schedule = make_fault_schedule(scenario)

    episode_id = (
        str(data["episode_id"].iloc[0])
        + "_" + scenario
    )

    for sensor in SENSORS:

        severity = schedule[sensor]["severity"]
        mode = schedule[sensor]["mode"]

        active = severity >= 0.5

        onset, eligible, target = (
            create_recurrence_labels(active)
        )

        for i in range(N):

            source = data.iloc[i]

            received = int(
                source[sensor + "_received"]
            )

            quality = float(
                source[sensor + "_quality"]
            )

            raw_bytes = int(
                source[sensor + "_raw_bytes"]
            )

            if mode[i] == "dropout":

                received = 0
                quality = np.nan
                raw_bytes = 0

            elif mode[i] == "degradation":

                attenuation = 1.0 - 0.8 * severity[i]

                quality *= attenuation

                if sensor in ["lidar", "radar"]:

                    quality = int(quality)
                    raw_bytes = int(quality) * 16

            observation_rows.append({
                "episode_id": episode_id,
                "step": i,
                "frame": int(source["frame"]),
                "sensor": sensor,
                "speed_kmh": float(source["speed_kmh"]),
                "received": received,
                "raw_bytes": raw_bytes,
                "quality": quality
            })

            truth_rows.append({
                "episode_id": episode_id,
                "step": i,
                "sensor": sensor,
                "scenario": scenario,
                "fault_mode": mode[i],
                "fault_severity": float(severity[i]),
                "failure_active": int(active[i]),
                "failure_onset": int(onset[i]),
                "recovery_eligible": int(eligible[i]),
                "recurrence_target": target[i]
            })

observations = pd.DataFrame(observation_rows)
ground_truth = pd.DataFrame(truth_rows)

keys = ["episode_id", "step", "sensor"]

assert not observations.duplicated(keys).any()
assert not ground_truth.duplicated(keys).any()

expected = N * len(SENSORS) * len(SCENARIOS)

assert len(observations) == expected
assert len(ground_truth) == expected

assert observations[keys].equals(
    ground_truth[keys]
)

print("\n===== FAULT INJECTION TESTS =====")

healthy = ground_truth[
    ground_truth["scenario"] == "healthy"
]

assert healthy["failure_active"].sum() == 0
assert healthy["failure_onset"].sum() == 0

print("[PASS] Healthy reference preserved")

dropouts = ground_truth["fault_mode"].eq("dropout")

assert observations.loc[
    dropouts, "received"
].eq(0).all()

assert observations.loc[
    dropouts, "quality"
].isna().all()

assert observations.loc[
    dropouts, "raw_bytes"
].eq(0).all()

print("[PASS] Temporary and intermittent dropouts")

degraded = ground_truth["fault_mode"].eq(
    "degradation"
)

assert degraded.any()

assert observations.loc[
    degraded, "received"
].eq(1).all()

original_quality = data.loc[
    ground_truth.loc[degraded, "step"].values,
    "camera_quality"
].values

assert np.all(
    observations.loc[
        degraded, "quality"
    ].values <= original_quality
)

print("[PASS] Progressive degradation")

recurring = ground_truth[
    (ground_truth["scenario"] == "recurrent_failure")
    & (ground_truth["sensor"] == "radar")
]

assert recurring["failure_onset"].sum() == 3

assert recurring["recurrence_target"].eq(1).any()

print("[PASS] Recurrent failure generation")

correlated = ground_truth[
    ground_truth["scenario"] ==
    "correlated_multi_sensor_failure"
]

simultaneous = correlated.groupby(
    "step"
)["failure_active"].sum()

assert simultaneous.eq(3).any()

print("[PASS] Correlated multi-sensor failures")

print("\n===== RECURRENCE LABEL VERIFICATION =====")

for (_, sensor), group in ground_truth.groupby(
    ["episode_id", "sensor"]
):

    group = group.sort_values("step")

    active = group["failure_active"].to_numpy()
    onset = group["failure_onset"].to_numpy()
    targets = group["recurrence_target"].to_numpy()

    for i, target in enumerate(targets):

        if np.isnan(target):
            continue

        assert active[i] == 0
        assert i >= HISTORY - 1
        assert i + HORIZON < N

        assert not active[
            i - RECOVERY + 1 : i + 1
        ].any()

        expected_target = int(
            onset[i + 1:i + HORIZON + 1].any()
        )

        assert int(target) == expected_target

print("[PASS] Prediction targets use future onsets")
print("[PASS] Active failures excluded from recurrence prediction")
print("[PASS] Incomplete future horizons excluded")
print("[PASS] Recovery eligibility verified")

for forbidden in [
    "fault_mode",
    "fault_severity",
    "failure_active",
    "failure_onset",
    "scenario",
    "recurrence_target"
]:
    assert forbidden not in observations.columns

print("[PASS] Fault ground truth separated from observations")

current_hash = hashlib.sha256(
    SOURCE.read_bytes()
).hexdigest()

assert current_hash == original_hash

print("[PASS] Original telemetry unchanged")

observations.to_csv(
    OUTPUT / "observations.csv",
    index=False
)

ground_truth.to_csv(
    OUTPUT / "ground_truth.csv",
    index=False
)

scenario_summary = ground_truth.groupby(
    "scenario"
).agg(
    total_rows=("sensor", "count"),
    failure_frames=("failure_active", "sum"),
    failure_onsets=("failure_onset", "sum"),
    eligible_frames=("recovery_eligible", "sum"),
    positive_targets=("recurrence_target", "sum")
).reset_index()

scenario_summary.to_csv(
    OUTPUT / "scenario_summary.csv",
    index=False
)

report = {
    "source_dataset": str(SOURCE),
    "source_sha256": original_hash,
    "source_episodes": 1,
    "derived_scenarios": len(SCENARIOS),
    "sensors": len(SENSORS),
    "observations": len(observations),
    "ground_truth_rows": len(ground_truth),
    "failure_onsets": int(
        ground_truth["failure_onset"].sum()
    ),
    "eligible_targets": int(
        ground_truth["recurrence_target"].notna().sum()
    ),
    "positive_targets": int(
        ground_truth["recurrence_target"].eq(1).sum()
    ),
    "negative_targets": int(
        ground_truth["recurrence_target"].eq(0).sum()
    ),
    "fault_model": "deterministic_telemetry_level_fixture",
    "eligible_for_independent_model_evaluation": False,
    "all_tests_passed": True
}

with (OUTPUT / "verification.json").open("w") as file:
    json.dump(report, file, indent=4)

print("\n===== SCENARIO SUMMARY =====")
print(scenario_summary.to_string(index=False))

print("\n===== FINAL RESULTS =====")
print(json.dumps(report, indent=4))

print("\nALL FAULT INJECTION TESTS PASSED")
