import sys
import json
import time
import hashlib

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)

ROOT = Path.cwd()

for directory in [
    "Scripts",
    "Scripts/v3",
    "Scripts/v4"
]:
    sys.path.insert(0, str(ROOT / directory))

from recurrence_hazard_features import (
    encode_features,
    feature_names
)

from risk_calibration import apply_calibration

OUT = ROOT / "Results/v5/independent_prediction_evaluation"

DATA = ROOT / "Datasets/processed/v5/final_independent_prediction"

PROTOCOL = ROOT / "Results/v5/independent_prediction_protocol"

EVIDENCE = ROOT / "Results/v5/independent_prediction_dataset"

OUT.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()

SENSORS = ["camera", "lidar", "radar"]

MODELS = [
    "short_history",
    "frozen_v4",
    "v5_combined",
    "v4_calibrated",
    "v5_calibrated"
]


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(Path(path).read_text())


def save_json(path, value):

    Path(path).write_text(
        json.dumps(
            value,
            indent=4,
            allow_nan=False
        )
    )


def verify_hashes(hashes):

    assert isinstance(hashes, dict)

    for name, expected in hashes.items():

        path = ROOT / name

        assert path.is_file(), name

        assert sha(path) == expected, (
            "Artifact changed: " + name
        )


print("=" * 65)
print("V5 INDEPENDENT PREDICTION EVALUATION")
print("=" * 65)

print("\n===== VERIFYING FROZEN RESEARCH =====")

protocol_hashes = read_json(
    PROTOCOL / "frozen_artifacts.json"
)

dataset_hashes = read_json(
    EVIDENCE / "generated_artifact_hashes.json"
)

protected_hashes = read_json(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

verify_hashes(protected_hashes)
verify_hashes(protocol_hashes)
verify_hashes(dataset_hashes)

print("[PASS] Previous research artifacts preserved")
print("[PASS] Frozen prediction protocol preserved")
print("[PASS] Independent dataset preserved")

previous_verification = read_json(
    EVIDENCE / "verification.json"
)

assert previous_verification[
    "all_implementation_checks_passed"
]

assert previous_verification[
    "matched_prediction_targets"
] == 270433

assert previous_verification[
    "positive_prediction_targets"
] == 92459

assert previous_verification[
    "observable_aligned_targets"
] == 263636

print("\n===== LOADING FROZEN MODELS =====")

short_path = (
    ROOT /
    "Models/baseline_prediction/gradient_boosting.joblib"
)

v4_path = (
    ROOT /
    "Models/v4/selected_predictor.joblib"
)

v5_path = (
    ROOT /
    "Models/v5/mixed_motion/v5_combined.joblib"
)

v4_calibration_path = (
    ROOT /
    "Models/v4/calibration.json"
)

v5_calibration_path = (
    ROOT /
    "Models/v5/mixed_motion_calibration/v5_combined.json"
)

short_checkpoint = joblib.load(short_path)

v4_checkpoint = joblib.load(v4_path)

v5_checkpoint = joblib.load(v5_path)

short_model = short_checkpoint["model"]

v4_model = v4_checkpoint["model"]

v5_model = v5_checkpoint["model"]

assert v4_checkpoint["variant"] == "target_cross"

assert v5_checkpoint["variant"] == "target_cross"

assert v4_checkpoint["feature_names"] == feature_names(
    "target_cross"
)

assert v5_checkpoint["feature_names"] == feature_names(
    "target_cross"
)

assert short_model.n_features_in_ == 102
assert v4_model.n_features_in_ == 69
assert v5_model.n_features_in_ == 69

assert sha(v5_path) == (
    "7e9c00c26c88ea4a630fae8949c345ab9126c3d2fa7111b96dafec8321d0cfbc"
)

v4_calibration = read_json(
    v4_calibration_path
)

v5_calibration = read_json(
    v5_calibration_path
)

assert v5_calibration["model_sha256"] == sha(v5_path)

assert set(v5_calibration["sensors"]) == set(SENSORS)

for model in [short_model, v4_model, v5_model]:

    assert np.array_equal(
        model.classes_,
        np.array([0, 1])
    )

print("[PASS] Short-history checkpoint loaded")
print("[PASS] V4 checkpoint loaded")
print("[PASS] V5 combined checkpoint loaded")
print("[PASS] Frozen calibration configurations loaded")

source_files = [
    short_path,
    v4_path,
    v5_path,
    v4_calibration_path,
    v5_calibration_path,
    DATA / "dataset_manifest.csv",
    PROTOCOL / "frozen_artifacts.json",
    EVIDENCE / "generated_artifact_hashes.json",
    EVIDENCE / "verification.json",
    ROOT / "Configs/v5/final_prediction_protocol.json",
    ROOT / "Scripts/v4/recurrence_hazard_features.py",
    ROOT / "Scripts/recurrence_memory.py",
    ROOT / "Scripts/v3/risk_calibration.py",
    Path(__file__).resolve()
]

source_hashes = {
    str(path.relative_to(ROOT)): sha(path)
    for path in source_files
}

print("\n===== VERIFYING MATCHED EPISODES =====")

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

assert len(manifest) == 120

assert manifest["episode_id"].is_unique

assert manifest["parent_episode_id"].nunique() == 30

assert manifest.groupby(
    "parent_episode_id"
).size().eq(4).all()

assert manifest["scenario"].nunique() == 4


def boolean_value(value):

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    value = str(value).strip().lower()

    assert value in [
        "true", "false", "1", "0"
    ]

    return value in ["true", "1"]


manifest["motion_qualified"] = (
    manifest["motion_qualified"].map(boolean_value)
)

assert int(manifest["motion_qualified"].sum()) == 116

print("[PASS] 120 matched fault episodes")
print("[PASS] 30 independent parent episodes")
print("[PASS] Motion sensitivity population identified")


def calibrated_v5(raw, sensor_index):

    result = np.empty(
        len(raw),
        dtype=np.float64
    )

    for index, name in enumerate(SENSORS):

        mask = sensor_index == index

        if mask.any():

            result[mask] = apply_calibration(
                raw[mask],
                v5_calibration["sensors"][name]
            )

    return result


def probability(model, features):

    values = model.predict_proba(
        features
    )[:, 1]

    assert np.isfinite(values).all()

    assert ((values >= 0) & (values <= 1)).all()

    return values


print("\n===== INDEPENDENT MODEL INFERENCE =====")

predictions = []

latency_rows = []

for index, row in enumerate(
    manifest.itertuples(index=False),
    1
):

    observation_path = ROOT / row.observation_path

    label_path = ROOT / row.label_path

    assert sha(observation_path) == row.observation_sha256

    assert sha(label_path) == row.label_sha256

    with np.load(
        observation_path,
        allow_pickle=False
    ) as observations:

        x = observations["x"]

    with np.load(
        label_path,
        allow_pickle=False
    ) as labels:

        target = labels["recurrence_target"]

        aligned = labels["aligned_eligible"]

        motion = labels["motion_condition"]

    assert x.shape == (1200, 3, 5)

    assert target.shape == (1200, 3)

    assert aligned.shape == target.shape

    assert np.isfinite(x).all()

    t, s = np.where(target >= 0)

    y = target[t, s].astype(np.int8)

    assert len(y) == row.eligible_targets

    assert int(y.sum()) == row.positive_targets

    assert set(np.unique(y)).issubset({0, 1})

    assert (t >= 59).all()

    if motion.ndim == 1:

        motion_values = motion[t]

    else:

        motion_values = motion[t, s]

    assert set(
        np.unique(motion_values)
    ).issubset({0, 1, 2})

    start = time.perf_counter()

    legacy = encode_features(
        x, t, s, "legacy_short"
    )

    short_feature_ms = (
        time.perf_counter() - start
    ) * 1000

    start = time.perf_counter()

    cross = encode_features(
        x, t, s, "target_cross"
    )

    cross_feature_ms = (
        time.perf_counter() - start
    ) * 1000

    assert legacy.shape == (len(y), 102)

    assert cross.shape == (len(y), 69)

    assert np.isfinite(legacy).all()

    assert np.isfinite(cross).all()

    scores = {}

    for name, model, features in [
        ("short_history", short_model, legacy),
        ("frozen_v4", v4_model, cross),
        ("v5_combined", v5_model, cross)
    ]:

        start = time.perf_counter()

        scores[name] = probability(
            model,
            features
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        latency_rows.append({
            "episode_id": row.episode_id,
            "model": name,
            "targets": len(y),
            "classifier_batch_ms": elapsed,
            "feature_batch_ms": (
                short_feature_ms
                if name == "short_history"
                else cross_feature_ms
            ),
            "scope": "offline_cpu_batch"
        })

    scores["v4_calibrated"] = apply_calibration(
        scores["frozen_v4"],
        v4_calibration
    )

    scores["v5_calibrated"] = calibrated_v5(
        scores["v5_combined"],
        s
    )

    for p in scores.values():

        assert np.isfinite(p).all()

        assert ((p >= 0) & (p <= 1)).all()

    frame = pd.DataFrame({
        "episode_id": row.episode_id,
        "parent_episode_id": row.parent_episode_id,
        "fault_family": row.scenario,
        "map": row.map,
        "weather": row.weather,
        "motion_qualified": row.motion_qualified,
        "frame_index": t,
        "sensor_index": s,
        "sensor": np.asarray(SENSORS)[s],
        "target": y,
        "observable_aligned": aligned[t, s].astype(bool),
        "motion_condition": motion_values,
        **scores
    })

    predictions.append(frame)

    if index % 10 == 0 or index == 120:

        print(
            "Verified episodes:",
            index, "/", 120,
            flush=True
        )

matched = pd.concat(
    predictions,
    ignore_index=True
)

assert len(matched) == 270433

assert int(matched["target"].sum()) == 92459

assert int(
    matched["observable_aligned"].sum()
) == 263636

assert not matched.duplicated([
    "episode_id",
    "frame_index",
    "sensor_index"
]).any()

assert matched[MODELS].notna().all().all()

print("[PASS] Identical prediction targets for all models")

matched.to_csv(
    OUT / "matched_predictions.csv.gz",
    index=False,
    compression="gzip"
)

pd.DataFrame(latency_rows).to_csv(
    OUT / "batch_latency_measurements.csv",
    index=False
)


def expected_calibration_error(y, p):

    bins = np.minimum(
        (p * 10).astype(int),
        9
    )

    ece = 0.0

    for index in range(10):

        mask = bins == index

        if mask.any():

            ece += (
                mask.mean()
                * abs(
                    y[mask].mean()
                    - p[mask].mean()
                )
            )

    return float(ece)


results = []


def evaluate(scope, group, subset):

    if subset.empty:

        return

    y = subset["target"].to_numpy()

    both_classes = len(np.unique(y)) == 2

    for name in MODELS:

        p = subset[name].to_numpy(
            dtype=np.float64
        )

        results.append({
            "scope": scope,
            "group": str(group),
            "model": name,
            "targets": len(y),
            "parents": int(
                subset["parent_episode_id"].nunique()
            ),
            "positive_rate": float(y.mean()),
            "average_precision": (
                float(average_precision_score(y, p))
                if both_classes else np.nan
            ),
            "roc_auc": (
                float(roc_auc_score(y, p))
                if both_classes else np.nan
            ),
            "brier_score": float(
                brier_score_loss(y, p)
            ),
            "log_loss": float(
                log_loss(
                    y,
                    np.clip(p, 1e-6, 1 - 1e-6),
                    labels=[0, 1]
                )
            ),
            "ece": expected_calibration_error(y, p)
        })


print("\n===== CALCULATING INDEPENDENT METRICS =====")

evaluate("primary", "all_parents", matched)

evaluate(
    "sensitivity",
    "motion_qualified",
    matched[matched["motion_qualified"]]
)

evaluate(
    "sensitivity",
    "observable_aligned",
    matched[matched["observable_aligned"]]
)

for column in [
    "fault_family",
    "motion_condition",
    "sensor",
    "map",
    "weather"
]:

    for group, subset in matched.groupby(column):

        if column == "motion_condition":

            group = {
                0: "stationary",
                1: "moving",
                2: "intermediate"
            }[int(group)]

        evaluate(
            column,
            group,
            subset
        )

metrics = pd.DataFrame(results)

metrics.to_csv(
    OUT / "prediction_comparison.csv",
    index=False
)

primary = metrics[
    metrics["scope"] == "primary"
].copy()

primary.to_csv(
    OUT / "primary_prediction_comparison.csv",
    index=False
)

print("\n===== PRIMARY PREDICTION COMPARISON =====")

print(
    primary[[
        "model",
        "targets",
        "average_precision",
        "roc_auc",
        "brier_score",
        "log_loss",
        "ece"
    ]].round(6).to_string(index=False)
)

print("\n===== FAULT FAMILY GENERALIZATION =====")

print(
    metrics[
        (metrics["scope"] == "fault_family")
        & metrics["model"].isin([
            "short_history",
            "frozen_v4",
            "v5_combined"
        ])
    ].pivot(
        index="group",
        columns="model",
        values="average_precision"
    ).round(6).to_string()
)

print("\n===== MOTION CONDITION GENERALIZATION =====")

print(
    metrics[
        (metrics["scope"] == "motion_condition")
        & metrics["model"].isin([
            "short_history",
            "frozen_v4",
            "v5_combined"
        ])
    ].pivot(
        index="group",
        columns="model",
        values="average_precision"
    ).round(6).to_string()
)

print("\n===== MOTION-COVERAGE SENSITIVITY =====")

print(
    metrics[
        (metrics["scope"] == "sensitivity")
        & metrics["model"].isin([
            "short_history",
            "frozen_v4",
            "v5_combined"
        ])
    ][[
        "group",
        "model",
        "targets",
        "parents",
        "average_precision"
    ]].round(6).to_string(index=False)
)

print("\n===== FINAL INTEGRITY VERIFICATION =====")

verify_hashes(protected_hashes)
verify_hashes(protocol_hashes)
verify_hashes(dataset_hashes)
verify_hashes(source_hashes)

print("[PASS] Previous research unchanged")
print("[PASS] Frozen models unchanged")
print("[PASS] Independent dataset unchanged")

save_json(
    OUT / "source_hashes.json",
    source_hashes
)

performance = primary.set_index("model")

v4_ap = float(
    performance.loc[
        "frozen_v4",
        "average_precision"
    ]
)

v5_ap = float(
    performance.loc[
        "v5_combined",
        "average_precision"
    ]
)

short_ap = float(
    performance.loc[
        "short_history",
        "average_precision"
    ]
)

verification = {
    "completed_implementation_step": "89D",
    "independent_parent_episodes": 30,
    "motion_qualified_parents": 29,
    "derived_fault_episodes": 120,
    "matched_prediction_targets": len(matched),
    "positive_prediction_targets": int(
        matched["target"].sum()
    ),
    "positive_target_rate": float(
        matched["target"].mean()
    ),
    "observable_aligned_targets": int(
        matched["observable_aligned"].sum()
    ),
    "compared_predictors": 3,
    "evaluated_probability_versions": 5,
    "primary_metric": "raw_average_precision",
    "primary_comparator": "frozen_v4",
    "short_history_ap": short_ap,
    "v4_average_precision": v4_ap,
    "v5_average_precision": v5_ap,
    "v5_vs_v4_improvement_pp": (
        100 * (v5_ap - v4_ap)
    ),
    "v5_vs_short_improvement_pp": (
        100 * (v5_ap - short_ap)
    ),
    "v5_point_estimate_improved": bool(v5_ap > v4_ap),
    "motion_sensitivity_analysis_completed": True,
    "fault_family_analysis_completed": True,
    "identical_prediction_targets": True,
    "matched_predictions_sha256": sha(
        OUT / "matched_predictions.csv.gz"
    ),
    "statistical_superiority_confirmed": False,
    "paired_bootstrap_pending": True,
    "model_retraining_performed": False,
    "test_calibration_fitting_performed": False,
    "test_based_model_selection_performed": False,
    "recovery_availability_resolved": False,
    "live_v5_recovery_verified": False,
    "original_artifacts_unchanged": True,
    "real_world_safety_certified": False,
    "execution_seconds": round(
        time.perf_counter() - started,
        3
    ),
    "all_implementation_checks_passed": True
}

save_json(
    OUT / "verification.json",
    verification
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 89D COMPLETED SUCCESSFULLY")
print("=" * 65)
