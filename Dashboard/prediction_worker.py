import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import (
    observable_faults,
    build_features
)

from recovery_supervisor import RecoverySupervisor

manifest = pd.read_csv(
    ROOT / "Datasets/processed/research_dataset/dataset_manifest.csv"
)

episode = sys.argv[1]

rows = manifest[
    (manifest["episode_id"] == episode) &
    (manifest["split"] == "validation")
]

assert len(rows) == 1, "Validation episode not found"

entry = rows.iloc[0]

with np.load(
    ROOT / entry["observation_path"],
    allow_pickle=False
) as data:
    x = data["x"]

assert x.ndim == 3
assert x.shape[1:] == (3, 5)
assert len(x) >= 60
assert np.isfinite(x).all()

model = joblib.load(
    ROOT / "Models/proposed/history_aware_recurrence.joblib"
)["model"]

config = json.loads(
    (ROOT / "Configs/recovery_policy.json").read_text()
)

policy = config["policies"]["proposed_risk_aware"]

faults = observable_faults(x)

n = len(x)

times = np.repeat(np.arange(59, n), 3)
sensors = np.tile(np.arange(3), n - 59)

features = build_features(
    x,
    times,
    sensors,
    include_memory=True
)

assert features.shape[1] == model.n_features_in_

risks = np.full((n, 3), np.nan)

risks[times, sensors] = model.predict_proba(features)[:, 1]

assert np.isfinite(risks[59:]).all()
assert ((risks[59:] >= 0) & (risks[59:] <= 1)).all()

# Confirm that a prediction uses no future observations.
t = n // 2

prefix_features = build_features(
    x[:t + 1],
    np.full(3, t),
    np.arange(3),
    include_memory=True
)

prefix_risks = model.predict_proba(
    prefix_features
)[:, 1]

assert np.allclose(prefix_risks, risks[t])

supervisor = RecoverySupervisor(
    dwell_frames=policy["dwell_frames"],
    risk_threshold=policy["risk_threshold"]
)

records = []
names = ["camera", "lidar", "radar"]

for t in range(n):

    decision = supervisor.step(
        faults[t],
        risks[t]
    )

    sensor_data = {}

    for i, name in enumerate(names):

        probability = risks[t, i]

        sensor_data[name] = {
            "observed_fault": bool(faults[t, i]),
            "received": bool(x[t, i, 0] >= 0.5),
            "valid": bool(x[t, i, 3] >= 0.5),
            "probability": (
                float(probability)
                if np.isfinite(probability)
                else None
            ),
            "quarantined": bool(
                decision["quarantined"][i]
            ),
            "restored": bool(
                decision["restored"][i]
            ),
            "healthy_streak": int(
                supervisor.healthy_streak[i]
            )
        }

    records.append({
        "frame": t,
        "time_seconds": t / 10,
        "mode": decision["mode"],
        "sensors": sensor_data
    })

print(json.dumps({
    "episode_id": episode,
    "split": "validation",
    "frames": n,
    "model": type(model).__name__,
    "feature_count": int(model.n_features_in_),
    "policy": policy,
    "causality_check": True,
    "records": records
}, allow_nan=False))
