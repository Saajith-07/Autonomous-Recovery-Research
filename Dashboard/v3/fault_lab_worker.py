import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import observable_faults, build_features
from recovery_supervisor import RecoverySupervisor

sys.path.insert(0, str(ROOT / "Scripts/v3"))

from fallback_aware_supervisor import FallbackAwareSupervisor
from risk_calibration import apply_calibration


DATA = ROOT / "Datasets/processed/research_dataset"
SENSORS = ["camera", "lidar", "radar"]

def simulate(settings):
    manifest = pd.read_csv(DATA / "dataset_manifest.csv")

    healthy = manifest[
        (manifest["split"] == "validation") &
        (manifest["scenario"] == "healthy")
    ]

    selected = healthy[
        healthy["episode_id"] == settings["episode"]
    ]

    if len(selected) != 1:
        raise ValueError("Select a recorded healthy validation episode")

    path = ROOT / selected.iloc[0]["observation_path"]

    with np.load(path, allow_pickle=False) as data:
        original = data["x"].copy()

    x = original.copy()
    n = len(x)

    start = int(settings["start"])
    duration = int(settings["duration"])
    gap = int(settings["gap"])

    intervals = [(start, start + duration)]

    if settings["recurrent"]:
        second = start + duration + gap
        intervals.append((second, second + duration))

    if start < 0 or duration < 1 or gap < 0:
        raise ValueError("Invalid fault timing")

    if intervals[-1][1] > n:
        raise ValueError("Fault exceeds recorded episode")

    injected = np.zeros((n, 3), dtype=bool)

    for sensor in settings["sensors"]:
        index = SENSORS.index(sensor)

        for begin, end in intervals:
            injected[begin:end, index] = True

            # Same missing-observation encoding as training.
            # Vehicle speed remains unchanged.
            x[begin:end, index, :4] = 0

    assert np.array_equal(
        x[:, :, 4], original[:, :, 4]
    )

    model = joblib.load(
        ROOT / "Models/proposed/history_aware_recurrence.joblib"
    )["model"]

    config = json.loads(
        (ROOT / "Configs/recovery_policy.json").read_text()
    )["policies"]["proposed_risk_aware"]

    times = np.repeat(np.arange(59, n), 3)
    sensors = np.tile(np.arange(3), n - 59)

    features = build_features(
        x, times, sensors, include_memory=True
    )

    assert features.shape[1] == model.n_features_in_

    probabilities = np.full((n, 3), np.nan)

    probabilities[59:] = model.predict_proba(
        features
    )[:, 1].reshape(-1, 3)

    detected = observable_faults(x)

    selected_policy = settings.get(
        "policy", "proposed_v3"
    )

    assert selected_policy in [
        "proposed_v1", "proposed_v3"
    ]

    if selected_policy == "proposed_v3":

        frozen = json.loads(
            (ROOT / "Configs/v3/frozen_recovery_policy.json")
            .read_text()
        )

        chosen = frozen["selected_policy"]

        assert chosen["supervisor"] == "fallback_aware"

        config = chosen["parameters"]

        calibration = json.loads(
            (ROOT / frozen["calibrator_path"]).read_text()
        )

        valid = np.isfinite(probabilities)

        probabilities[valid] = apply_calibration(
            probabilities[valid],
            calibration
        )

        supervisor = FallbackAwareSupervisor(**config)

    else:

        supervisor = RecoverySupervisor(**config)

    records = []
    previous_fault = np.zeros(3, dtype=bool)

    for t in range(n):
        decision = supervisor.step(
            detected[t], probabilities[t]
        )

        assert decision["quarantined"][detected[t]].all()

        previous_fault |= detected[t]

        row = {
            "frame": t,
            "time": t / 10,
            "mode": decision["mode"]
        }

        for j, sensor in enumerate(SENSORS):
            risk = probabilities[t, j]

            applicable = (
                previous_fault[j]
                and not detected[t, j]
                and np.isfinite(risk)
            )

            row[sensor + "_risk"] = (
                float(risk) if applicable else None
            )

            row[sensor + "_injected"] = bool(injected[t, j])
            row[sensor + "_fault"] = bool(detected[t, j])

            row[sensor + "_quarantined"] = bool(
                decision["quarantined"][j]
            )

            row[sensor + "_restored"] = bool(
                decision["restored"][j]
            )

        records.append(row)

    return {
        "selected_policy": selected_policy,
        "experiment_settings": settings,
        "episode": settings["episode"],
        "injected_frames": int(injected.sum()),
        "policy": config,
        "records": records
    }

if __name__ == "__main__":
    result = simulate(json.loads(sys.argv[1]))
    print(json.dumps(result, allow_nan=False))
