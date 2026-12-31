import sys
import json
import time
import hashlib

from pathlib import Path

import numpy as np

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import observable_faults

from dynamic_simplex_reference import (
    ObservableTransitionModel,
    DynamicSimplexReference
)

SENSORS = ["camera", "lidar", "radar"]

configuration = json.loads(
    (
        ROOT /
        "Configs/v5_extension/frozen_reference_policy.json"
    ).read_text()
)

path = ROOT / configuration["transition_model_path"]

assert hashlib.sha256(
    path.read_bytes()
).hexdigest() == configuration["transition_model_sha256"]

assert hashlib.sha256(
    (
        ROOT /
        "Scripts/v5_extension/dynamic_simplex_reference.py"
    ).read_bytes()
).hexdigest() == configuration["implementation_sha256"]

payload = json.loads(path.read_text())

model = ObservableTransitionModel(
    payload["counts"],
    payload["smoothing"]
)

supervisor = DynamicSimplexReference(
    model,
    **configuration["configuration"]
)

scaler = json.loads(
    (
        ROOT /
        "Datasets/processed/research_dataset/training_scaler.json"
    ).read_text()
)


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

        parameters = scaler["sensor_parameters"][sensor]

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
    "policy": configuration["configuration"]
})

processed = 0

for line in sys.stdin:

    try:

        request = json.loads(line)

        if request.get("command") == "shutdown":

            send({"status": "stopped"})

            break

        start = time.perf_counter()

        assert request["step"] == processed

        observation = normalize(request)

        current = observable_faults(
            observation[None, :, :]
        )[0]

        decision = supervisor.step(current)

        assert not np.any(
            current & ~decision["quarantined"]
        )

        processed += 1

        risks = decision["risk"].tolist()

        send({

            "status": "ok",

            "step": request["step"],

            "mode": decision["mode"],

            "observed_faults": current.tolist(),

            "quarantined":
                decision["quarantined"].tolist(),

            "restored":
                decision["restored"].tolist(),

            "risk": risks,

            "raw_risk": risks,

            "risk_scope":
                "next_frame_observable_fault_probability",

            "fallback_restored":
                [False, False, False],

            "normalized_observation":
                observation.tolist(),

            "worker_latency_ms": (
                time.perf_counter() - start
            ) * 1000

        })

    except Exception as exc:

        send({
            "status": "error",
            "message": str(exc)
        })

        sys.exit(1)

