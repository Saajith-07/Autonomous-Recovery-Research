import sys
from pathlib import Path

sys.path.insert(
    0, str(Path.cwd() / "Scripts")
)
import os
import json
import time

import joblib


sys.path.insert(
    0, str(Path.cwd() / "Scripts/v3")
)

sys.path.insert(
    0, str(Path.cwd() / "Scripts/v4")
)

from streaming_recurrence import StreamingRecurrence
from streaming_hazard import StreamingHazard
from recurrence_hazard_features import feature_names

from fallback_aware_supervisor import FallbackAwareSupervisor
from risk_calibration import apply_calibration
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



calibration = None
stream = None

if policy_name == "proposed_v4":

    import hashlib

    model_path = Path(
        "Models/v4/selected_predictor.joblib"
    )

    calibration_path = Path(
        "Models/v4/calibration.json"
    )

    frozen_policy = json.loads(
        Path(
            "Configs/v4/frozen_recovery_policy.json"
        ).read_text()
    )

    assert hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest() == frozen_policy["predictor_sha256"]

    assert hashlib.sha256(
        calibration_path.read_bytes()
    ).hexdigest() == frozen_policy["calibrator_sha256"]

    checkpoint = joblib.load(model_path)

    assert checkpoint["variant"] == "target_cross"

    assert checkpoint["feature_names"] == feature_names(
        "target_cross"
    )

    configuration = frozen_policy["configuration"]

    assert configuration["type"] == "fixed"
    assert configuration["risk"] == "v4"

    policy = configuration["parameters"]

    supervisor = RecoverySupervisor(**policy)

    calibration = json.loads(
        calibration_path.read_text()
    )

    stream = StreamingHazard()

    include_memory = False

elif policy_name == "proposed_v3":


    checkpoint = joblib.load(
        "Models/proposed/history_aware_recurrence.joblib"
    )

    with open(
        "Configs/v3/frozen_recovery_policy.json"
    ) as file:

        frozen_policy = json.load(file)

    assert frozen_policy["improved_policy_selected"]

    policy = frozen_policy["selected_policy"]["parameters"]

    assert (
        frozen_policy["selected_policy"]["supervisor"]
        == "fallback_aware"
    )

    supervisor = FallbackAwareSupervisor(**policy)

    with open(
        frozen_policy["calibrator_path"]
    ) as file:

        calibration = json.load(file)

    stream = StreamingRecurrence()

    include_memory = True

elif policy_name == "proposed_risk_aware":

    checkpoint = joblib.load(
        "Models/proposed/history_aware_recurrence.joblib"
    )

    policy = config[policy_name]

    supervisor = RecoverySupervisor(**policy)

    include_memory = True

elif policy_name == "short_history_predictive":

    checkpoint = joblib.load(
        "Models/baseline_prediction/gradient_boosting.joblib"
    )

    policy = config[policy_name]

    supervisor = RecoverySupervisor(**policy)

    include_memory = False

else:

    raise ValueError(policy_name)

model = checkpoint["model"]

SENSORS = ["camera", "lidar", "radar"]

history = []
processed_steps = 0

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


        assert request["step"] == processed_steps

        processed_steps += 1

        observation = normalize(request)

        probabilities = np.full(3, np.nan)

        raw_probabilities = np.full(3, np.nan)

        if policy_name in ("proposed_v3", "proposed_v4"):

            current_fault = observable_faults(
                observation[None, :, :]
            )[0]

            features = stream.update(observation)

            if features is not None:

                raw_probabilities = (
                    model.predict_proba(features)[:, 1]
                )

                probabilities = apply_calibration(
                    raw_probabilities,
                    calibration
                )

        else:

            history.append(observation)

            x = np.asarray(
                history, dtype=np.float32
            )

            current_fault = observable_faults(x)[-1]

            if len(history) >= 60:

                features = build_features(
                    x,
                    np.full(3, len(x) - 1),
                    np.arange(3),
                    include_memory=include_memory
                )

                raw_probabilities = (
                    model.predict_proba(features)[:, 1]
                )

                probabilities = raw_probabilities.copy()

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
            "worker_latency_ms": elapsed,
            "normalized_observation": observation.tolist(),
            "raw_risk": [
                float(value)
                if np.isfinite(value) else None
                for value in raw_probabilities
            ],
            "fallback_restored": result.get(
                "fallback_restored",
                np.zeros(3, dtype=bool)
            ).tolist()
        })

    except Exception as exc:

        send({
            "status": "error",
            "message": str(exc)
        })

        break
