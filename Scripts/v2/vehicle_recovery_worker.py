import sys
from pathlib import Path

sys.path.insert(
    0, str(Path.cwd() / "Scripts")
)
import os
import json
import time

import joblib
import numpy as np

from recurrence_memory import (
    observable_faults,
    build_features
)

from recovery_supervisor import RecoverySupervisor

with open(
    "Datasets/processed/research_dataset/training_scaler.json"
) as file:

    scaler = json.load(file)

with open("Configs/recovery_policy.json") as file:

    config = json.load(file)["policies"]

policy_name = os.environ["PAIR_POLICY"]


if policy_name == "v2_conservative":

    checkpoint = joblib.load(
        "Models/v2/robust_predictor.joblib"
    )

    policy = {
        "dwell_frames": 5,
        "risk_threshold": 0.10
    }

elif policy_name == "proposed_risk_aware":

    checkpoint = joblib.load(
        "Models/proposed/history_aware_recurrence.joblib"
    )

    policy = config[policy_name]

else:

    checkpoint = joblib.load(
        "Models/baseline_prediction/gradient_boosting.joblib"
    )

    policy = config[policy_name]

model = checkpoint["model"]

include_memory = checkpoint.get(
    "include_memory",
    policy_name == "proposed_risk_aware"
)

supervisor = RecoverySupervisor(
    dwell_frames=policy["dwell_frames"],
    risk_threshold=policy["risk_threshold"]
)

SENSORS = ["camera", "lidar", "radar"]

history = []

def send(payload):

    print(
        json.dumps(payload, allow_nan=False),
        flush=True
    )

def normalize(request):

    result = np.zeros(
        (3, 5), dtype=np.float32
    )

    speed = (
        request["speed_kmh"]
        - scaler["speed"]["median"]
    ) / scaler["speed"]["scale"]

    for j, sensor in enumerate(SENSORS):

        data = request["sensors"][sensor]

        parameters = scaler[
            "sensor_parameters"
        ][sensor]

        received = bool(data["received"])

        valid = (
            received
            and bool(data["finite"])
            and data["quality"] is not None
        )

        result[j, 0] = float(received)
        result[j, 3] = float(valid)
        result[j, 4] = speed

        if valid:

            result[j, 1] = (
                np.log1p(data["raw_bytes"])
                - parameters["bytes"]["median"]
            ) / parameters["bytes"]["scale"]

            result[j, 2] = (
                np.log1p(data["quality"])
                - parameters["quality"]["median"]
            ) / parameters["quality"]["scale"]

    assert np.isfinite(result).all()

    return result

send({
    "status": "ready",
    "policy": policy
})

for line in sys.stdin:

    try:

        request = json.loads(line)

        if request.get("command") == "shutdown":

            send({"status": "stopped"})
            break

        start = time.perf_counter()

        assert request["step"] == len(history)

        history.append(normalize(request))

        x = np.asarray(
            history, dtype=np.float32
        )

        current_fault = observable_faults(x)[-1]

        probabilities = np.full(
            3, np.nan
        )

        if len(history) >= 60 and policy["risk_threshold"] is not None:

            features = build_features(
                x,
                np.full(3, len(x) - 1),
                np.arange(3),
                include_memory=include_memory
            )

            probabilities = (
                model.predict_proba(features)[:, 1]
            )

        result = supervisor.step(
            current_fault,
            probabilities
        )

        assert not np.any(
            current_fault & ~result["quarantined"]
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        send({
            "status": "ok",
            "step": request["step"],
            "mode": result["mode"],
            "observed_faults": current_fault.tolist(),
            "quarantined":
                result["quarantined"].tolist(),
            "restored": result["restored"].tolist(),
            "risk": [
                float(value)
                if np.isfinite(value) else None
                for value in probabilities
            ],
            "worker_latency_ms": elapsed
        })

    except Exception as exc:

        send({
            "status": "error",
            "message": str(exc)
        })

        break
