import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

RAW = ROOT / "Datasets/raw/multi_episode"
OUT = ROOT / "Datasets/processed/research_dataset"

OUT.mkdir(parents=True, exist_ok=True)

SENSORS = ["camera", "lidar", "radar"]

FEATURES = [
    "received",
    "normalized_log_bytes",
    "normalized_log_quality",
    "valid_observation",
    "normalized_speed"
]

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

manifest = pd.read_csv(
    "Configs/episode_manifest.csv"
)

assert len(manifest) == 40
assert manifest["episode_id"].is_unique

print("=" * 65)
print("RESEARCH DATASET PREPARATION")
print("=" * 65)

print("\n===== SOURCE DATASET INTEGRITY =====")

sources = {}
source_hashes = {}
collision_reports = []

for entry in manifest.to_dict("records"):

    episode = entry["episode_id"]

    folder = RAW / episode

    path = folder / "sensor_telemetry.csv"
    report_path = folder / "results.json"

    assert path.is_file(), episode
    assert report_path.is_file(), episode

    with report_path.open() as file:
        report = json.load(file)

    data = pd.read_csv(path).sort_values(
        "step"
    ).reset_index(drop=True)

    assert report["all_passed"]
    assert len(data) == 1200
    assert data["step"].tolist() == list(range(1200))
    assert data["frame"].is_unique
    assert data["episode_id"].eq(episode).all()
    assert data["split"].eq(entry["split"]).all()
    assert data["seed"].eq(entry["seed"]).all()
    assert data["weather"].eq(entry["weather"]).all()
    assert data["injected_fault"].eq(0).all()

    sources[episode] = data

    source_hashes[episode] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    events = sorted(
        event["frame"]
        for event in report.get("collision_events", [])
    )

    clusters = 0
    previous = None

    for frame in events:

        if previous is None or frame - previous > 10:
            clusters += 1

        previous = frame

    first_collision_step = -1

    if events:

        matching = data.loc[
            data["frame"] >= events[0],
            "step"
        ]

        if not matching.empty:
            first_collision_step = int(matching.iloc[0])

    collision_reports.append({
        "episode_id": episode,
        "split": entry["split"],
        "map": entry["map"],
        "weather": entry["weather"],
        "collision_callbacks": len(events),
        "approximate_contact_clusters": clusters,
        "first_collision_step": first_collision_step
    })

collision_df = pd.DataFrame(collision_reports)

collision_df.to_csv(
    OUT / "collision_audit.csv",
    index=False
)

print("[PASS] All 40 source episodes verified")

print(
    "Collision-affected episodes:",
    int(collision_df["collision_callbacks"].gt(0).sum())
)

print(
    "Collision callbacks:",
    int(collision_df["collision_callbacks"].sum())
)

print(
    "Approximate contact clusters:",
    int(collision_df["approximate_contact_clusters"].sum())
)

print("\n===== DATASET SPLIT VERIFICATION =====")

train_seeds = set(
    manifest.loc[manifest["split"] == "train", "seed"]
)

validation_seeds = set(
    manifest.loc[
        manifest["split"] == "validation", "seed"
    ]
)

test_seeds = set(
    manifest.loc[
        manifest["split"].str.startswith("test"),
        "seed"
    ]
)

assert not train_seeds.intersection(validation_seeds)
assert not train_seeds.intersection(test_seeds)
assert not validation_seeds.intersection(test_seeds)

print("[PASS] Training, validation and test seeds separated")

train_ids = manifest.loc[
    manifest["split"] == "train",
    "episode_id"
].tolist()

train_maps = set(
    manifest.loc[manifest["split"] == "train", "map"]
)

unseen_maps = set(
    manifest.loc[
        manifest["split"] == "test_unseen_map",
        "map"
    ]
)

assert not train_maps.intersection(unseen_maps)

train_weather = set(
    manifest.loc[manifest["split"] == "train", "weather"]
)

unseen_weather = set(
    manifest.loc[
        manifest["split"] == "test_unseen_weather",
        "weather"
    ]
)

assert not train_weather.intersection(unseen_weather)

print("[PASS] Unseen maps and weather verified")

print("\n===== TRAINING-ONLY NORMALIZATION =====")

def robust_parameters(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    assert len(values) > 0

    median = float(np.median(values))

    q25, q75 = np.percentile(values, [25, 75])

    scale = max(float(q75 - q25), 0.1)

    return {
        "median": median,
        "scale": scale
    }

scaler = {
    "fit_split": "train",
    "fit_episode_ids": train_ids,
    "sensor_parameters": {}
}

for sensor in SENSORS:

    qualities = []
    sizes = []

    for episode in train_ids:

        data = sources[episode]

        valid = (
            data[sensor + "_received"].eq(1)
            & data[sensor + "_finite"].eq(1)
        )

        qualities.extend(
            np.log1p(
                data.loc[
                    valid, sensor + "_quality"
                ].to_numpy()
            )
        )

        sizes.extend(
            np.log1p(
                data.loc[
                    valid, sensor + "_raw_bytes"
                ].to_numpy()
            )
        )

    scaler["sensor_parameters"][sensor] = {
        "quality": robust_parameters(qualities),
        "bytes": robust_parameters(sizes)
    }

scaler["speed"] = robust_parameters(
    np.concatenate([
        sources[episode]["speed_kmh"].to_numpy()
        for episode in train_ids
    ])
)

with (OUT / "training_scaler.json").open("w") as file:
    json.dump(scaler, file, indent=4)

print("[PASS] Normalization fitted only on training data")

def stable_seed(text):

    digest = hashlib.sha256(
        text.encode("utf-8")
    ).digest()

    return int.from_bytes(digest[:8], "little")

def create_schedule(n, scenario, rng):

    severity = np.zeros((n, 3), dtype=np.float32)
    mode = np.zeros((n, 3), dtype=np.int8)

    sensor = int(rng.integers(0, 3))

    def dropout(sensor_id, start, end):

        start = max(0, start)
        end = min(n, end)

        severity[start:end, sensor_id] = 1.0
        mode[start:end, sensor_id] = 1

    def degradation(sensor_id, start, end, values):

        start = max(0, start)
        end = min(n, end)

        if end > start:

            severity[start:end, sensor_id] = (
                values[:end - start]
            )

            mode[start:end, sensor_id] = 2

    start = int(rng.integers(70, 180))

    if scenario == "temporary_dropout":

        duration = int(rng.integers(10, 80))

        dropout(sensor, start, start + duration)

    elif scenario == "intermittent_failure":

        while start < n - 45:

            duration = int(rng.integers(2, 8))

            dropout(
                sensor, start, start + duration
            )

            start += duration + int(
                rng.integers(5, 45)
            )

    elif scenario == "progressive_degradation":

        events = int(rng.integers(1, 4))

        for _ in range(events):

            rise = int(rng.integers(20, 70))
            fall = int(rng.integers(10, 40))

            peak = float(rng.uniform(0.65, 1.0))

            values = np.concatenate([
                np.linspace(0.05, peak, rise),
                np.linspace(peak, 0.05, fall)
            ])

            degradation(
                sensor,
                start,
                start + len(values),
                values
            )

            start += len(values) + int(
                rng.integers(10, 100)
            )

            if start >= n - 45:
                break

    elif scenario == "recurrent_failure":

        high_risk = bool(rng.integers(0, 2))

        while start < n - 45:

            duration = int(rng.integers(5, 30))

            dropout(
                sensor, start, start + duration
            )

            if high_risk:

                gap = int(rng.integers(7, 35))

            else:

                gap = int(rng.integers(35, 150))

            if rng.random() < 0.25:

                high_risk = not high_risk

            start += duration + gap

    elif scenario == "correlated_multi_sensor_failure":

        affected = rng.choice(
            3,
            size=int(rng.integers(2, 4)),
            replace=False
        )

        while start < n - 45:

            duration = int(rng.integers(6, 25))

            for sensor_id in affected:

                jitter = int(rng.integers(-3, 4))

                dropout(
                    int(sensor_id),
                    start + jitter,
                    start + jitter + duration
                )

            start += duration + int(
                rng.integers(8, 100)
            )

    elif scenario == "unseen_fault_process":

        # Held-out process with heavy-tailed recovery gaps
        # and a mixture of dropout and degradation.

        while start < n - 45:

            duration = int(
                np.clip(
                    rng.lognormal(2.5, 0.7),
                    4, 45
                )
            )

            if rng.random() < 0.5:

                dropout(
                    sensor, start, start + duration
                )

            else:

                values = np.full(
                    duration,
                    rng.uniform(0.55, 0.95)
                )

                degradation(
                    sensor,
                    start,
                    start + duration,
                    values
                )

            gap = int(
                np.clip(
                    rng.lognormal(3.3, 1.0),
                    6, 200
                )
            )

            start += duration + gap

    return severity, mode

def make_labels(severity):

    n = len(severity)

    active = severity >= 0.5

    onset = active & ~np.vstack([
        np.zeros((1, 3), dtype=bool),
        active[:-1]
    ])

    target = np.full((n, 3), -1, dtype=np.int8)

    eligible = np.zeros((n, 3), dtype=bool)

    for sensor in range(3):

        seen_failure = False
        healthy_streak = 0

        for i in range(n):

            if active[i, sensor]:

                seen_failure = True
                healthy_streak = 0

            else:

                healthy_streak += 1

            valid = (
                seen_failure
                and not active[i, sensor]
                and healthy_streak >= RECOVERY
                and i >= HISTORY - 1
                and i + HORIZON < n
            )

            if valid:

                eligible[i, sensor] = True

                target[i, sensor] = int(
                    onset[
                        i + 1:i + HORIZON + 1,
                        sensor
                    ].any()
                )

    assert np.all(target[~eligible] == -1)
    assert not np.any(eligible & active)

    return active, onset, eligible, target

print("\n===== STOCHASTIC DATASET GENERATION =====")

derived_manifest = []

for index, entry in enumerate(
    manifest.to_dict("records"), 1
):

    parent = entry["episode_id"]
    source = sources[parent]

    scenarios = list(SCENARIOS)

    if entry["split"] == "test_id":

        scenarios.append("unseen_fault_process")

    for scenario in scenarios:

        episode = parent + "__" + scenario

        split = entry["split"]

        if scenario == "unseen_fault_process":
            split = "test_unseen_fault"

        seed = stable_seed(episode)

        rng = np.random.default_rng(seed)

        n = len(source)

        severity, mode = create_schedule(
            n, scenario, rng
        )

        active, onset, eligible, target = (
            make_labels(severity)
        )

        # Five observable features for each of three sensors.
        x = np.zeros((n, 3, 5), dtype=np.float32)

        natural_missing = np.zeros(
            (n, 3), dtype=bool
        )

        speed_parameters = scaler["speed"]

        normalized_speed = (
            source["speed_kmh"].to_numpy()
            - speed_parameters["median"]
        ) / speed_parameters["scale"]

        for j, sensor in enumerate(SENSORS):

            received = source[
                sensor + "_received"
            ].to_numpy(dtype=np.float32, copy=True)

            quality = source[
                sensor + "_quality"
            ].to_numpy(dtype=float, copy=True)

            raw_bytes = source[
                sensor + "_raw_bytes"
            ].to_numpy(dtype=float, copy=True)

            valid = (
                received.astype(bool)
                & source[
                    sensor + "_finite"
                ].fillna(0).to_numpy().astype(bool)
                & np.isfinite(quality)
            )

            natural_missing[:, j] = received == 0

            dropout = mode[:, j] == 1
            degraded = mode[:, j] == 2

            received[dropout] = 0
            valid[dropout] = False
            quality[dropout] = np.nan
            raw_bytes[dropout] = 0

            quality[degraded] *= (
                1.0 - 0.8 * severity[degraded, j]
            )

            if sensor != "camera":

                quality[degraded] = np.floor(
                    quality[degraded]
                )

                raw_bytes[degraded] = (
                    quality[degraded] * 16
                )

            params = scaler[
                "sensor_parameters"
            ][sensor]

            normalized_quality = (
                np.log1p(quality)
                - params["quality"]["median"]
            ) / params["quality"]["scale"]

            normalized_bytes = (
                np.log1p(raw_bytes)
                - params["bytes"]["median"]
            ) / params["bytes"]["scale"]

            # Missing values are masked rather than using
            # future observations or backward filling.

            normalized_quality[~valid] = 0.0
            normalized_bytes[~valid] = 0.0

            x[:, j, 0] = received
            x[:, j, 1] = normalized_bytes
            x[:, j, 2] = normalized_quality
            x[:, j, 3] = valid.astype(np.float32)
            x[:, j, 4] = normalized_speed

        assert x.shape == (1200, 3, 5)
        assert np.isfinite(x).all()

        folder = OUT / split / episode

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        np.savez_compressed(
            folder / "observations.npz",
            x=x
        )

        # Ground truth remains physically separate
        # from the observable model input.

        np.savez_compressed(
            folder / "labels.npz",
            severity=severity,
            fault_mode=mode,
            failure_active=active,
            failure_onset=onset,
            recovery_eligible=eligible,
            recurrence_target=target,
            natural_missing=natural_missing
        )

        derived_manifest.append({
            "episode_id": episode,
            "parent_episode_id": parent,
            "split": split,
            "map": entry["map"],
            "weather": entry["weather"],
            "scenario": scenario,
            "fault_seed": str(seed),
            "frames": n,
            "sensor_observations": n * 3,
            "failure_onsets": int(onset.sum()),
            "eligible_targets": int(eligible.sum()),
            "positive_targets": int(
                (target == 1).sum()
            ),
            "negative_targets": int(
                (target == 0).sum()
            ),
            "observation_path": str(
                (folder / "observations.npz").relative_to(ROOT)
            ),
            "label_path": str(
                (folder / "labels.npz").relative_to(ROOT)
            )
        })

    print(
        "[PASS] Parent episode",
        index, "/", len(manifest),
        "|", parent,
        flush=True
    )

derived = pd.DataFrame(derived_manifest)

assert len(derived) == 250
assert derived["episode_id"].is_unique

print("\n===== DATA LEAKAGE AUDIT =====")

train_parents = set(
    derived.loc[
        derived["split"] == "train",
        "parent_episode_id"
    ]
)

validation_parents = set(
    derived.loc[
        derived["split"] == "validation",
        "parent_episode_id"
    ]
)

test_parents = set(
    derived.loc[
        derived["split"].str.startswith("test"),
        "parent_episode_id"
    ]
)

assert not train_parents.intersection(validation_parents)
assert not train_parents.intersection(test_parents)
assert not validation_parents.intersection(test_parents)

assert set(
    scaler["fit_episode_ids"]
) == train_parents

assert not derived.loc[
    derived["split"].isin(["train", "validation"]),
    "scenario"
].eq("unseen_fault_process").any()

print("[PASS] Parent driving episodes isolated by split")
print("[PASS] Training-only normalization verified")
print("[PASS] Unseen fault process excluded from training")
print("[PASS] Feature arrays contain only observable inputs")

print("\n===== TARGET AND FILE VERIFICATION =====")

for entry in derived.to_dict("records"):

    with np.load(entry["observation_path"]) as observations:

        x = observations["x"]

        assert x.shape == (1200, 3, 5)
        assert np.isfinite(x).all()

    with np.load(entry["label_path"]) as labels:

        target = labels["recurrence_target"]
        eligible = labels["recovery_eligible"]
        active = labels["failure_active"]
        onset = labels["failure_onset"]

        assert target.shape == (1200, 3)
        assert not np.any(active & eligible)

        assert np.all(target[~eligible] == -1)

        for i, j in np.argwhere(eligible):

            assert i >= HISTORY - 1
            assert i + HORIZON < 1200

            assert not active[
                i - RECOVERY + 1:i + 1, j
            ].any()

            expected = int(
                onset[
                    i + 1:i + HORIZON + 1,
                    j
                ].any()
            )

            assert target[i, j] == expected

print("[PASS] Every generated feature and label file verified")

for episode, digest in source_hashes.items():

    path = RAW / episode / "sensor_telemetry.csv"

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == digest

print("[PASS] Original CARLA datasets unchanged")

derived.to_csv(
    OUT / "dataset_manifest.csv",
    index=False
)

summary = derived.groupby("split").agg(
    derived_episodes=("episode_id", "count"),
    parent_episodes=("parent_episode_id", "nunique"),
    sensor_observations=("sensor_observations", "sum"),
    failure_onsets=("failure_onsets", "sum"),
    eligible_targets=("eligible_targets", "sum"),
    positive_targets=("positive_targets", "sum"),
    negative_targets=("negative_targets", "sum")
).reset_index()

summary.to_csv(
    OUT / "dataset_summary.csv",
    index=False
)

assert summary["positive_targets"].gt(0).all()
assert summary["negative_targets"].gt(0).all()

report = {
    "source_episodes": 40,
    "derived_episodes": len(derived),
    "sensor_observations": int(
        derived["sensor_observations"].sum()
    ),
    "failure_onsets": int(
        derived["failure_onsets"].sum()
    ),
    "eligible_targets": int(
        derived["eligible_targets"].sum()
    ),
    "positive_targets": int(
        derived["positive_targets"].sum()
    ),
    "negative_targets": int(
        derived["negative_targets"].sum()
    ),
    "sensor_order": SENSORS,
    "feature_order": FEATURES,
    "history_window": HISTORY,
    "forecast_horizon": HORIZON,
    "recovery_frames": RECOVERY,
    "ineligible_target_value": -1,
    "normalization_fit_split": "train",
    "fault_generation": "stochastic_telemetry_level",
    "all_checks_passed": True
}

with (OUT / "verification.json").open("w") as file:
    json.dump(report, file, indent=4)

print("\n===== DATASET DISTRIBUTION =====")

print(summary.to_string(index=False))

print("\n===== FINAL VERIFICATION =====")

print(json.dumps(report, indent=4))

print("\nALL RESEARCH DATASET CHECKS PASSED")
