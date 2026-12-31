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
sys.path.insert(0, str(ROOT / "Scripts/v3"))

from recurrence_memory import (
    observable_faults,
    recurrence_memory,
    build_features
)

from risk_calibration import apply_calibration

DATA = ROOT / "Datasets/processed/research_dataset"

AUG = ROOT / "Datasets/processed/v2_augmentation"

OUT = ROOT / "Results/v4/diagnostics"

SENSORS = ["camera", "lidar", "radar"]


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


print("===== LOADING PROTECTED RESEARCH MODELS =====")

paths = {
    "short_history":
        ROOT / "Models/baseline_prediction/gradient_boosting.joblib",

    "proposed_v1":
        ROOT / "Models/proposed/history_aware_recurrence.joblib",

    "augmented_v2":
        ROOT / "Models/v2/robust_predictor.joblib"
}

checkpoints = {
    name: joblib.load(path)
    for name, path in paths.items()
}

hashes = {
    str(path): sha256(path)
    for path in paths.values()
}

calibration_path = (
    ROOT / "Models/v3/calibration/proposed_v1.json"
)

calibration = json.loads(
    calibration_path.read_text()
)

hashes[str(calibration_path)] = sha256(
    calibration_path
)

print("[PASS] Existing trained models loaded")

print("===== DEVELOPMENT DATA SEPARATION =====")

original = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

original = original[
    original["split"].isin([
        "train", "validation"
    ])
].copy()

original["dataset"] = "original"

augmented = pd.read_csv(
    AUG / "augmentation_manifest.csv"
)

assert set(
    augmented["split"]
).issubset({
    "train", "validation"
})

augmented["dataset"] = "augmented"

manifest = pd.concat(
    [original, augmented],
    ignore_index=True
)

train_parents = set(
    manifest.loc[
        manifest["split"] == "train",
        "parent_episode_id"
    ]
)

validation_parents = set(
    manifest.loc[
        manifest["split"] == "validation",
        "parent_episode_id"
    ]
)

assert train_parents.isdisjoint(
    validation_parents
)

assert not manifest["episode_id"].duplicated().any()

print(
    "[PASS] Training parents:",
    len(train_parents)
)

print(
    "[PASS] Validation parents:",
    len(validation_parents)
)

print("[PASS] Previous test observations excluded")

records = []

detector_records = []

print("===== OBSERVABLE FAILURE AND TARGET AUDIT =====")

for number, entry in enumerate(
    manifest.to_dict("records"),
    start=1
):

    with np.load(
        ROOT / entry["observation_path"],
        allow_pickle=False
    ) as file:

        x = file["x"]

    with np.load(
        ROOT / entry["label_path"],
        allow_pickle=False
    ) as file:

        target = file["recurrence_target"]

        active = file["failure_active"].astype(bool)

    observed = observable_faults(x)

    memory = recurrence_memory(x)

    memory = memory[:, :54].reshape(
        len(x), 3, 18
    )

    t, s = np.where(
        target >= 0
    )

    for j, sensor in enumerate(SENSORS):

        truth = active[:, j]

        detector = observed[:, j]

        detector_records.append({
            "split": entry["split"],
            "dataset": entry["dataset"],
            "scenario": entry["scenario"],
            "sensor": sensor,
            "parent_episode_id":
                entry["parent_episode_id"],

            "matched_fault_frames":
                int((truth & detector).sum()),

            "injected_fault_not_detected":
                int((truth & ~detector).sum()),

            "observed_fault_without_injection":
                int((~truth & detector).sum()),

            "matched_healthy_frames":
                int((~truth & ~detector).sum())
        })

    if len(t) == 0:
        continue

    y = target[t, s].astype(int)

    assert np.isin(y, [0, 1]).all()

    assert not active[t, s].any()

    count = memory[t, s, 1]

    age = memory[t, s, 6]

    observed_eligible = (
        (count > 0)
        & ~observed[t, s]
        & (age >= 5)
    )

    age_bin = np.select(
        [
            count == 0,
            observed[t, s],
            age <= 10,
            age <= 20,
            age <= 40,
            age <= 80,
            age <= 160
        ],
        [
            "no_observed_history",
            "currently_observed_fault",
            "01_05_to_10",
            "02_11_to_20",
            "03_21_to_40",
            "04_41_to_80",
            "05_81_to_160"
        ],
        default="06_over_160"
    )

    frame = pd.DataFrame({
        "split": entry["split"],
        "dataset": entry["dataset"],
        "scenario": entry["scenario"],
        "episode_id": entry["episode_id"],
        "parent_episode_id":
            entry["parent_episode_id"],
        "frame": t,
        "sensor_index": s,
        "sensor": np.asarray(SENSORS)[s],
        "target": y,
        "observed_fault_now": observed[t, s],
        "observable_eligible": observed_eligible,
        "observed_fault_count": count,
        "observed_healthy_age": age,
        "age_bin": age_bin
    })

    if entry["split"] == "validation":

        full = build_features(
            x, t, s,
            include_memory=True
        )

        short = build_features(
            x, t, s,
            include_memory=False
        )

        assert full.shape[1] == 160
        assert short.shape[1] == 102

        frame["short_history"] = checkpoints[
            "short_history"
        ]["model"].predict_proba(short)[:, 1]

        frame["proposed_v1"] = checkpoints[
            "proposed_v1"
        ]["model"].predict_proba(full)[:, 1]

        checkpoint_v2 = checkpoints[
            "augmented_v2"
        ]

        v2_features = (
            full
            if checkpoint_v2["include_memory"]
            else short
        )

        frame["augmented_v2"] = checkpoint_v2[
            "model"
        ].predict_proba(v2_features)[:, 1]

        frame["proposed_v3"] = apply_calibration(
            frame["proposed_v1"].to_numpy(),
            calibration
        )

    records.append(frame)

    if number % 20 == 0:

        print(
            "Processed episodes:",
            number, "/", len(manifest),
            flush=True
        )

data = pd.concat(
    records,
    ignore_index=True
)

assert not data.duplicated([
    "episode_id",
    "frame",
    "sensor_index"
]).any()

training = data[
    data["split"] == "train"
].copy()

validation = data[
    data["split"] == "validation"
].copy()

assert len(training) == 106019

assert len(validation) == 90439

print(
    "[PASS] Training diagnostic targets:",
    len(training)
)

print(
    "[PASS] Validation diagnostic targets:",
    len(validation)
)

print("===== DOMAIN DISTRIBUTION SHIFT =====")

distribution = data.groupby([
    "split",
    "dataset",
    "scenario"
]).agg(
    samples=("target", "size"),
    parent_episodes=("parent_episode_id", "nunique"),
    positive_rate=("target", "mean"),
    observable_eligibility_rate=(
        "observable_eligible", "mean"
    ),
    observed_fault_rate=(
        "observed_fault_now", "mean"
    ),
    mean_observed_fault_count=(
        "observed_fault_count", "mean"
    ),
    mean_healthy_age=(
        "observed_healthy_age", "mean"
    )
).reset_index()

distribution.to_csv(
    OUT / "domain_distribution.csv",
    index=False
)

print(
    distribution.round(4).to_string(
        index=False
    )
)

print("===== DETECTOR AGREEMENT =====")

detector = pd.DataFrame(
    detector_records
).groupby([
    "split",
    "dataset",
    "scenario",
    "sensor"
], as_index=False)[[
    "matched_fault_frames",
    "injected_fault_not_detected",
    "observed_fault_without_injection",
    "matched_healthy_frames"
]].sum()

detected = detector[
    "matched_fault_frames"
]

missed = detector[
    "injected_fault_not_detected"
]

detector["injected_fault_detection_rate"] = (
    detected /
    (detected + missed).replace(0, np.nan)
)

detector.to_csv(
    OUT / "detector_agreement.csv",
    index=False
)

print(
    detector.groupby([
        "split", "dataset"
    ])[[
        "matched_fault_frames",
        "injected_fault_not_detected",
        "observed_fault_without_injection"
    ]].sum().to_string()
)

print("===== CAUSAL AGE-BASED DIAGNOSTIC BASELINE =====")

prior = float(
    training["target"].mean()
)

# Diagnostic estimator fitted only on training targets.
# No fault-scenario labels are used as predictors.

age_counts = training.groupby([
    "sensor",
    "age_bin"
])["target"].agg([
    "sum", "count"
])

lookup = {}

for key, row in age_counts.iterrows():

    lookup[key] = (
        float(row["sum"]) + 100 * prior
    ) / (
        int(row["count"]) + 100
    )

validation["age_only"] = [
    lookup.get(
        (sensor, age),
        prior
    )
    for sensor, age in zip(
        validation["sensor"],
        validation["age_bin"]
    )
]

validation["training_prior"] = prior

print("[PASS] Simple training-only age estimator")

print("===== MATCHED VALIDATION COMPARISON =====")

MODELS = [
    "training_prior",
    "age_only",
    "short_history",
    "proposed_v1",
    "augmented_v2",
    "proposed_v3"
]


def evaluate(frame, domain):

    results = []

    if frame["target"].nunique() < 2:
        return results

    y = frame["target"].to_numpy()

    prevalence = float(y.mean())

    for model in MODELS:

        p = frame[model].to_numpy()

        assert np.isfinite(p).all()

        ap = average_precision_score(y, p)

        results.append({
            "domain": domain,
            "model": model,
            "targets": len(frame),
            "parent_episodes":
                frame["parent_episode_id"].nunique(),
            "prevalence": prevalence,
            "average_precision": ap,
            "ap_skill": (
                ap - prevalence
            ) / (
                1 - prevalence
            ),
            "roc_auc": roc_auc_score(y, p),
            "brier_score": brier_score_loss(y, p)
        })

    return results


metrics = []

metrics.extend(
    evaluate(
        validation,
        "all_validation"
    )
)

for dataset, group in validation.groupby(
    "dataset"
):

    metrics.extend(
        evaluate(
            group,
            str(dataset)
        )
    )

for scenario, group in validation.groupby(
    "scenario"
):

    metrics.extend(
        evaluate(
            group,
            "family:" + scenario
        )
    )

for status, group in validation.groupby(
    "observable_eligible"
):

    metrics.extend(
        evaluate(
            group,
            "observable_eligible:" + str(status)
        )
    )

results = pd.DataFrame(metrics)

results.to_csv(
    OUT / "matched_validation_metrics.csv",
    index=False
)

print(
    results[
        results["domain"].isin([
            "original",
            "augmented",
            "all_validation",
            "family:alternating_regimes"
        ])
    ].round(4).to_string(index=False)
)

print("===== HISTORICAL RECURRENCE SIGNAL ANALYSIS =====")

age_profile = data.groupby([
    "split",
    "dataset",
    "age_bin"
]).agg(
    targets=("target", "size"),
    positive_rate=("target", "mean"),
    mean_fault_count=(
        "observed_fault_count", "mean"
    )
).reset_index()

age_profile.to_csv(
    OUT / "recurrence_age_profile.csv",
    index=False
)

eligibility = data.groupby([
    "split",
    "dataset"
]).agg(
    targets=("target", "size"),
    observable_eligibility_rate=(
        "observable_eligible", "mean"
    ),
    observed_fault_during_target=(
        "observed_fault_now", "sum"
    )
).reset_index()

eligibility.to_csv(
    OUT / "eligibility_disagreement.csv",
    index=False
)

print(
    eligibility.round(4).to_string(
        index=False
    )
)

validation.to_csv(
    OUT / "validation_diagnostic_predictions.csv.gz",
    index=False,
    compression="gzip"
)

print("===== FINAL INTEGRITY VERIFICATION =====")

for path, digest in hashes.items():

    assert sha256(
        Path(path)
    ) == digest

report = {
    "completed_implementation_step": 67,
    "development_training_targets":
        len(training),
    "development_validation_targets":
        len(validation),
    "training_parent_episodes":
        len(train_parents),
    "validation_parent_episodes":
        len(validation_parents),
    "evaluated_diagnostic_predictors":
        len(MODELS),
    "domain_distribution_analyzed": True,
    "observable_detector_agreement_analyzed": True,
    "eligibility_disagreement_analyzed": True,
    "causal_age_signal_analyzed": True,
    "existing_model_weights_modified": False,
    "previous_test_observations_loaded": False,
    "new_independent_test_required": True,
    "root_cause_interpretation_pending": True,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("STEP 67 COMPLETED SUCCESSFULLY")
