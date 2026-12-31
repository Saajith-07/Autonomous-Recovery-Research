import sys
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import build_features

SOURCE = ROOT / "Results/v2/vehicle_trials"
OUT = ROOT / "Results/v2/independent_analysis"

protocol = json.loads(
    (ROOT / "Configs/v2/vehicle_protocol.json").read_text()
)

verification = json.loads(
    (SOURCE / "verification.json").read_text()
)

assert verification["all_technical_checks_passed"]
assert verification["completed_trials"] == 18

for path, expected in protocol["artifact_hashes"].items():

    assert hashlib.sha256(
        (ROOT / path).read_bytes()
    ).hexdigest() == expected

print("[PASS] Frozen experimental artifacts unchanged")

SENSORS = ["camera", "lidar", "radar"]

scaler = json.loads(
    (
        ROOT /
        "Datasets/processed/research_dataset/"
        "training_scaler.json"
    ).read_text()
)

checkpoints = {
    "short_history": joblib.load(
        "Models/baseline_prediction/gradient_boosting.joblib"
    ),
    "original_v1": joblib.load(
        "Models/proposed/history_aware_recurrence.joblib"
    ),
    "augmented_v2": joblib.load(
        "Models/v2/robust_predictor.joblib"
    )
}

def read_run(scenario, policy):

    name = "v2_{}_{}_{}".format(
        scenario["map"],
        scenario["seed"],
        policy
    )

    folder = SOURCE / name

    rows = [
        json.loads(line)
        for line in (
            folder / "live_trace.jsonl"
        ).read_text().splitlines()
    ]

    report = json.loads(
        (folder / "results.json").read_text()
    )

    assert len(rows) == 600
    assert report["policy"] == policy

    for index, row in enumerate(rows):

        assert row["step"] == index

        expected = {
            event["sensor"]
            for event in scenario["fault_events"]
            if event["start"] <= index < event["end"]
        }

        assert set(row["injected_faults"]) == expected

    return rows, report, folder

def injected_labels(rows):

    active = np.asarray([
        [
            name in row["injected_faults"]
            for name in SENSORS
        ]
        for row in rows
    ], dtype=bool)

    onset = active & ~np.vstack([
        np.zeros((1, 3), dtype=bool),
        active[:-1]
    ])

    future = np.zeros_like(active)

    for offset in range(1, 21):
        future[:-offset] |= onset[offset:]

    return active, onset, future

def normalized_observations(rows):

    n = len(rows)

    x = np.zeros((n, 3, 5), dtype=np.float32)

    speeds = {
        row["control_frame"]: row["speed_kmh"]
        for row in rows
    }

    missing_speed = []

    for t, row in enumerate(rows):

        source_speed = speeds.get(row["source_frame"])

        if source_speed is None:

            missing_speed.append(t)

            # Initial frames predate the recorded control
            # speed stream. Excluded from eligible windows.
            source_speed = 0.0

        normalized_speed = (
            source_speed - scaler["speed"]["median"]
        ) / scaler["speed"]["scale"]

        for j, sensor in enumerate(SENSORS):

            data = row["observations"][sensor]

            params = scaler["sensor_parameters"][sensor]

            received = bool(data["received"])

            valid = (
                received
                and bool(data["finite"])
                and data["quality"] is not None
            )

            x[t, j, 0] = float(received)
            x[t, j, 3] = float(valid)
            x[t, j, 4] = normalized_speed

            if valid:

                x[t, j, 1] = (
                    np.log1p(data["raw_bytes"])
                    - params["bytes"]["median"]
                ) / params["bytes"]["scale"]

                x[t, j, 2] = (
                    np.log1p(data["quality"])
                    - params["quality"]["median"]
                ) / params["quality"]["scale"]

    assert missing_speed == [0, 1, 2], missing_speed
    assert np.isfinite(x).all()

    return x

def recurrence_targets(active, future):

    n = len(active)

    target = np.full((n, 3), -1, dtype=np.int8)

    for s in range(3):

        seen = False
        healthy = 0

        for t in range(n):

            if active[t, s]:
                seen = True
                healthy = 0
            else:
                healthy += 1

            eligible = (
                seen
                and not active[t, s]
                and healthy >= 5
                and t >= 62
                and t + 20 < n
            )

            if eligible:
                target[t, s] = int(future[t, s])

    return target

print("===== INDEPENDENT MATCHED PREDICTION =====")

prediction_frames = []
vehicle_rows = []
source_hashes = {}
risk_reconstruction = []

for scenario in protocol["scenarios"]:

    route_hashes = []
    seed = scenario["seed"]

    for policy in protocol["policies"]:

        rows, report, folder = read_run(
            scenario, policy
        )

        route_hashes.append(report["route_hash"])

        for file in [
            folder / "results.json",
            folder / "live_trace.jsonl",
            folder / "route.json"
        ]:

            source_hashes[
                str(file.relative_to(ROOT))
            ] = hashlib.sha256(
                file.read_bytes()
            ).hexdigest()

        active, onset, future = injected_labels(rows)

        quarantine = np.asarray([
            row["response"]["quarantined"]
            for row in rows
        ], dtype=bool)

        observed = np.asarray([
            row["response"]["observed_faults"]
            for row in rows
        ], dtype=bool)

        restored = np.asarray([
            row["response"]["restored"]
            for row in rows
        ], dtype=bool)

        evaluable = restored.copy()
        evaluable[-20:] = False

        premature = evaluable & (active | future)

        unsafe_injected = int(
            (active & ~quarantine).sum()
        )

        assert unsafe_injected == 0

        vehicle_rows.append({
            "scenario": seed,
            "fault_family": scenario["fault_family"],
            "policy": policy,
            "route_progress": report["route_progress"],
            "route_completed": int(
                report["route_completed"]
            ),
            "collision_free_completion": int(
                report["collision_free_completion"]
            ),
            "collision_incident": int(
                report["collision_incident"]
            ),
            "collision_callbacks": report["collision_callbacks"],
            "distance_m": report["distance_travelled_m"],
            "normal_rate": (
                report["mode_counts"].get("normal", 0) / 600
            ),
            "fallback_rate": (
                report["mode_counts"].get("fallback", 0) / 600
            ),
            "supervisor_normal_rate": np.mean(
                ~quarantine.any(axis=1)
            ),
            "goal_stop_frames": report["mode_counts"].get(
                "goal_stop", 0
            ),
            "unsafe_injected_frames": unsafe_injected,
            "observably_healthy_withheld_frames": int(
                (~active & ~observed & quarantine).sum()
            ),
            "restorations": int(restored.sum()),
            "evaluable_restorations": int(evaluable.sum()),
            "premature": int(premature.sum()),
            "mean_latency_ms": report["mean_roundtrip_latency_ms"],
            "p95_latency_ms": report["p95_roundtrip_latency_ms"],
            "completion_seconds": (
                report["route_completion_step"] / 10
                if report["route_completion_step"] is not None
                else np.nan
            )
        })

        # All predictors receive the same reference trajectory.
        if policy != protocol["prediction_evaluation_reference"]:
            continue

        x = normalized_observations(rows)

        target = recurrence_targets(active, future)

        t, s = np.where(target >= 0)

        if not len(t):
            continue

        frame = pd.DataFrame({
            "scenario": seed,
            "fault_family": scenario["fault_family"],
            "frame": t,
            "sensor": np.asarray(SENSORS)[s],
            "target": target[t, s]
        })

        full = build_features(
            x, t, s, include_memory=True
        )

        short = build_features(
            x, t, s, include_memory=False
        )

        for name, checkpoint in checkpoints.items():

            memory = checkpoint.get(
                "include_memory",
                name != "short_history"
            )

            frame[name] = checkpoint["model"].predict_proba(
                full if memory else short
            )[:, 1]

        recorded = np.asarray([
            rows[i]["response"]["risk"][j]
            for i, j in zip(t, s)
        ], dtype=float)

        valid = np.isfinite(recorded)

        if valid.any():

            error = np.abs(
                recorded[valid]
                - frame["short_history"].to_numpy()[valid]
            )

            risk_reconstruction.append({
                "scenario": seed,
                "compared_scores": int(valid.sum()),
                "mean_absolute_difference": float(error.mean()),
                "maximum_absolute_difference": float(error.max())
            })

        prediction_frames.append(frame)

        print(
            "[PASS] Reference trajectory:",
            seed,
            "| Targets:", len(frame),
            "| Positive:", int(frame.target.sum())
        )

    assert len(set(route_hashes)) == 1

predictions = pd.concat(
    prediction_frames, ignore_index=True
)

vehicles = pd.DataFrame(vehicle_rows)

assert predictions.scenario.nunique() == 6
assert len(vehicles) == 18

predictions.to_csv(
    OUT / "paired_prediction_scores.csv",
    index=False
)

vehicles.to_csv(
    OUT / "vehicle_episode_metrics.csv",
    index=False
)

pd.DataFrame(risk_reconstruction).to_csv(
    OUT / "prediction_reconstruction_audit.csv",
    index=False
)

print("===== PREDICTION METRIC COMPARISON =====")

prediction_metrics = []

groups = [("pooled", predictions)] + list(
    predictions.groupby("fault_family")
)

for family, group in groups:

    y = group.target.to_numpy()

    if np.unique(y).size < 2:
        continue

    for model in checkpoints:

        probability = group[model].to_numpy()

        prediction_metrics.append({
            "fault_family": family,
            "model": model,
            "targets": len(group),
            "positive_rate": float(y.mean()),
            "average_precision": average_precision_score(
                y, probability
            ),
            "roc_auc": roc_auc_score(y, probability),
            "brier_score": brier_score_loss(
                y, probability
            )
        })

prediction_table = pd.DataFrame(prediction_metrics)

prediction_table.to_csv(
    OUT / "prediction_comparison.csv", index=False
)

print(prediction_table.to_string(index=False))

print("===== VEHICLE POLICY COMPARISON =====")

vehicle_metrics = []

for policy, group in vehicles.groupby("policy"):

    evaluated = int(
        group.evaluable_restorations.sum()
    )

    premature = int(group.premature.sum())

    vehicle_metrics.append({
        "policy": policy,
        "trials": len(group),
        "completed_routes": int(group.route_completed.sum()),
        "collision_free_routes": int(
            group.collision_free_completion.sum()
        ),
        "collision_trials": int(group.collision_incident.sum()),
        "mean_route_progress": group.route_progress.mean(),
        "mean_distance_m": group.distance_m.mean(),
        "mean_normal_rate": group.normal_rate.mean(),
        "mean_fallback_rate": group.fallback_rate.mean(),
        "unsafe_injected_frames": int(
            group.unsafe_injected_frames.sum()
        ),
        "healthy_withheld_frames": int(
            group.observably_healthy_withheld_frames.sum()
        ),
        "restorations": int(group.restorations.sum()),
        "premature": premature,
        "premature_rate": (
            premature / evaluated
            if evaluated else np.nan
        ),
        "mean_latency_ms": group.mean_latency_ms.mean(),
        "mean_trial_p95_latency_ms": group.p95_latency_ms.mean()
    })

vehicle_table = pd.DataFrame(vehicle_metrics)

vehicle_table.to_csv(
    OUT / "vehicle_comparison.csv",
    index=False
)

print(vehicle_table.to_string(index=False))

print("===== PAIRED CLUSTER BOOTSTRAP =====")

rng = np.random.default_rng(42)

seeds = sorted(predictions.scenario.unique())

BOOTSTRAPS = 1000

samples = rng.choice(
    seeds,
    size=(BOOTSTRAPS, len(seeds)),
    replace=True
)

prediction_ci = []

for proposed, baseline in [
    ("augmented_v2", "original_v1"),
    ("augmented_v2", "short_history"),
    ("original_v1", "short_history")
]:

    groups = {
        seed: predictions[
            predictions.scenario == seed
        ]
        for seed in seeds
    }

    point = (
        average_precision_score(
            predictions.target, predictions[proposed]
        )
        - average_precision_score(
            predictions.target, predictions[baseline]
        )
    )

    differences = []

    for sample in samples:

        resampled = pd.concat(
            [groups[seed] for seed in sample],
            ignore_index=True
        )

        if resampled.target.nunique() < 2:
            continue

        differences.append(
            average_precision_score(
                resampled.target, resampled[proposed]
            )
            - average_precision_score(
                resampled.target, resampled[baseline]
            )
        )

    assert differences

    low, high = np.percentile(
        differences, [2.5, 97.5]
    )

    prediction_ci.append({
        "proposed": proposed,
        "baseline": baseline,
        "ap_difference": point,
        "ci_lower": low,
        "ci_upper": high,
        "independent_scenarios": len(seeds),
        "valid_bootstrap_replicates": len(differences)
    })

prediction_bootstrap = pd.DataFrame(prediction_ci)

prediction_bootstrap.to_csv(
    OUT / "prediction_bootstrap.csv",
    index=False
)

print(prediction_bootstrap.to_string(index=False))

vehicle_ci = []

for proposed, baseline in [
    ("proposed_risk_aware", "short_history_predictive"),
    ("v2_conservative", "proposed_risk_aware")
]:

    for metric in [
        "collision_free_completion",
        "collision_incident",
        "route_progress",
        "distance_m",
        "normal_rate",
        "fallback_rate",
        "observably_healthy_withheld_frames",
        "premature",
        "mean_latency_ms",
        "p95_latency_ms"
    ]:

        pivot = vehicles.pivot(
            index="scenario",
            columns="policy",
            values=metric
        )

        diff = pivot[proposed] - pivot[baseline]

        resampled = [
            diff.loc[sample].mean()
            for sample in samples
        ]

        low, high = np.percentile(
            resampled, [2.5, 97.5]
        )

        vehicle_ci.append({
            "proposed": proposed,
            "baseline": baseline,
            "metric": metric,
            "mean_paired_difference": float(diff.mean()),
            "ci_lower": float(low),
            "ci_upper": float(high),
            "independent_scenarios": len(seeds)
        })

vehicle_bootstrap = pd.DataFrame(vehicle_ci)

vehicle_bootstrap.to_csv(
    OUT / "vehicle_bootstrap.csv",
    index=False
)

print(vehicle_bootstrap.to_string(index=False))

for file, expected in source_hashes.items():

    assert hashlib.sha256(
        Path(file).read_bytes()
    ).hexdigest() == expected

for file, expected in protocol["artifact_hashes"].items():

    assert hashlib.sha256(
        Path(file).read_bytes()
    ).hexdigest() == expected

report = {
    "independent_route_scenarios": len(seeds),
    "paired_live_trials": len(vehicles),
    "matched_prediction_targets": len(predictions),
    "prediction_models": len(checkpoints),
    "bootstrap_replicates": BOOTSTRAPS,
    "prediction_reference_policy": (
        protocol["prediction_evaluation_reference"]
    ),
    "initial_speed_frames_excluded_from_windows": 3,
    "model_retraining": False,
    "threshold_modification": False,
    "frozen_artifacts_unchanged": True,
    "source_evidence_unchanged": True,
    "statistical_interpretation": (
        "Exploratory paired cluster bootstrap with six routes"
    ),
    "ground_truth": (
        "Injected telemetry dropout events, not physical "
        "sensor-failure ground truth"
    ),
    "all_verification_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=2)
)

(OUT / "source_hashes.json").write_text(
    json.dumps(source_hashes, indent=2)
)

print("===== FINAL INDEPENDENT VERIFICATION =====")

print(json.dumps(report, indent=2))

print("STEP 48 INDEPENDENT ANALYSIS COMPLETED")
