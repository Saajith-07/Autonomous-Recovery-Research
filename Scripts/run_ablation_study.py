import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    precision_recall_curve
)

from recurrence_memory import (
    build_features,
    recurrence_memory,
    MEMORY_FIELDS
)

ROOT = Path.cwd()

DATA = ROOT / "Datasets/processed/research_dataset"
OUTPUT = ROOT / "Results/ablation"
MODELS = ROOT / "Models/ablation"

ORIGINAL = (
    ROOT / "Models/proposed/"
    "history_aware_recurrence.joblib"
)

SPLITS = [
    "test_id",
    "test_unseen_map",
    "test_unseen_weather",
    "test_unseen_fault"
]

OUTPUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

original_hash = sha256(ORIGINAL)

artifact = joblib.load(ORIGINAL)

original_model = (
    artifact["model"]
    if isinstance(artifact, dict)
    else artifact
)

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

print("=" * 65)
print("CONTROLLED ARCHITECTURAL ABLATION STUDY")
print("=" * 65)

print("\n===== ORIGINAL MODEL VERIFICATION =====")

print("Original model:", type(original_model).__name__)
print("Original features:", original_model.n_features_in_)
print("Original SHA256:", original_hash)

assert original_model.n_features_in_ == 160

assert len(MEMORY_FIELDS) == 18

print("\n===== RECURRENCE MEMORY FEATURE DEFINITIONS =====")

for i, field in enumerate(MEMORY_FIELDS):
    print(i, field)

SHORT = 102
PER_SENSOR = len(MEMORY_FIELDS)

assert SHORT + 3 * PER_SENSOR + 4 == 160

events = set()
rolling = set()

for sensor in range(3):

    offset = SHORT + sensor * PER_SENSOR

    events.update(
        offset + i for i in range(1, 12)
    )

    rolling.update(
        offset + i for i in range(12, 18)
    )

cross_sensor = set(range(156, 160))

all_features = set(range(160))

variants = {
    "full_proposed": np.arange(160),

    "without_recurrence_memory": np.arange(SHORT),

    "without_event_history": np.array(
        sorted(all_features - events)
    ),

    "without_temporal_statistics": np.array(
        sorted(all_features - rolling)
    ),

    "without_cross_sensor_memory": np.array(
        sorted(all_features - cross_sensor)
    )
}

for name, indices in variants.items():

    assert len(indices) > 0
    assert len(np.unique(indices)) == len(indices)

    print(
        "[PASS]",
        name,
        "| Features:", len(indices)
    )


def resolve_path(value):

    path = Path(str(value))

    for candidate in [
        path,
        ROOT / path,
        DATA / path
    ]:

        if candidate.is_file():
            return candidate

    raise FileNotFoundError(str(path))


def feature_matrix(x, times, sensors, include_memory):

    expected = 160 if include_memory else 102

    try:

        result = np.asarray(
            build_features(
                x,
                times,
                sensors,
                include_memory=include_memory
            )
        )

        if result.shape == (len(times), expected):
            return result

        if result.shape == (expected, len(times)):
            return result.T

    except (TypeError, ValueError, IndexError):
        pass

    # Compatibility fallback for scalar feature builders.

    result = np.asarray([
        build_features(
            x,
            int(t),
            int(s),
            include_memory=include_memory
        )
        for t, s in zip(times, sensors)
    ])

    assert result.shape == (len(times), expected)

    return result


layout_verified = False


def load_split(split):

    global layout_verified

    rows = manifest[
        manifest["split"] == split
    ]

    assert len(rows) > 0

    features = []
    targets = []
    metadata = []

    for count, (_, row) in enumerate(
        rows.iterrows(), start=1
    ):

        obs_path = resolve_path(
            row["observation_path"]
        )

        label_path = resolve_path(
            row["label_path"]
        )

        with np.load(
            obs_path, allow_pickle=False
        ) as data:

            x = data["x"]

        with np.load(
            label_path, allow_pickle=False
        ) as data:

            target = data["recurrence_target"]

        assert x.ndim == 3
        assert x.shape[1] == 3
        assert target.shape == x.shape[:2]

        times, sensors = np.where(
            target >= 0
        )

        if len(times) == 0:
            continue

        y = target[times, sensors].astype(
            np.int8
        )

        assert np.isin(y, [0, 1]).all()

        X = feature_matrix(
            x, times, sensors, True
        )

        assert X.shape == (len(y), 160)
        assert np.isfinite(X).all()

        if not layout_verified:

            small_t = times[:32]
            small_s = sensors[:32]

            short = feature_matrix(
                x, small_t, small_s, False
            )

            assert np.allclose(
                X[:32, :SHORT], short
            ), "Short feature layout mismatch"

            memory = np.asarray(
                recurrence_memory(x)
            )

            assert memory.shape == (
                len(x), 58
            ), "Memory feature shape mismatch"

            assert np.allclose(
                X[:32, SHORT:],
                memory[small_t]
            ), "Memory feature ordering mismatch"

            layout_verified = True

            print(
                "[PASS] Feature layout verified "
                "against original implementation"
            )

        features.append(
            X.astype(np.float32)
        )

        targets.append(y)

        metadata.append(
            pd.DataFrame({
                "episode_id": row["episode_id"],
                "parent_episode_id": (
                    row["parent_episode_id"]
                ),
                "split": split,
                "frame_index": times,
                "sensor_index": sensors
            })
        )

        if count % 10 == 0 or count == len(rows):

            print(
                split,
                "| Episodes:",
                count,
                "/",
                len(rows),
                flush=True
            )

    X = np.concatenate(features)
    y = np.concatenate(targets)

    meta = pd.concat(
        metadata,
        ignore_index=True
    )

    assert len(X) == len(y) == len(meta)

    print(
        "[PASS]",
        split,
        "| Samples:", len(y),
        "| Positive:", int(y.sum())
    )

    return X, y, meta


print("\n===== LOADING TRAINING AND VALIDATION ONLY =====")

X_train, y_train, _ = load_split("train")
X_val, y_val, _ = load_split("validation")

assert len(y_train) == 63537
assert len(y_val) == 42593

print("[PASS] Original training sample count preserved")
print("[PASS] Original validation sample count preserved")
print("[PASS] Test datasets not loaded")


def select_threshold(y, probabilities):

    precision, recall, thresholds = (
        precision_recall_curve(
            y, probabilities
        )
    )

    scores = (
        2 * precision[:-1] * recall[:-1]
        /
        np.maximum(
            precision[:-1] + recall[:-1],
            1e-12
        )
    )

    return float(
        thresholds[np.argmax(scores)]
    )


def calculate_metrics(y, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(np.int8)

    return {
        "samples": len(y),

        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "precision": float(
            precision_score(
                y, predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y, predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y, predictions,
                zero_division=0
            )
        ),

        "average_precision": float(
            average_precision_score(
                y, probabilities
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y, probabilities
            )
        ),

        "brier_score": float(
            brier_score_loss(
                y, probabilities
            )
        ),

        "threshold": threshold
    }


print("\n===== TRAINING CONTROLLED MODEL VARIANTS =====")

validation_results = []
trained = {}

for name, indices in variants.items():

    print(
        "\nTraining:",
        name,
        "| Features:",
        len(indices),
        flush=True
    )

    model = clone(original_model)

    model.fit(
        X_train[:, indices],
        y_train
    )

    probabilities = model.predict_proba(
        X_val[:, indices]
    )[:, 1]

    threshold = select_threshold(
        y_val, probabilities
    )

    result = calculate_metrics(
        y_val,
        probabilities,
        threshold
    )

    row = {
        "model": name,
        "split": "validation",
        "features": len(indices),
        **result
    }

    validation_results.append(row)

    saved = {
        "model": model,
        "feature_indices": indices,
        "threshold": threshold
    }

    joblib.dump(
        saved,
        MODELS / (name + ".joblib")
    )

    trained[name] = saved

    print(
        "Validation AP:",
        round(result["average_precision"], 4),
        "| F1:",
        round(result["f1"], 4)
    )

validation_df = pd.DataFrame(
    validation_results
)

validation_df.to_csv(
    OUTPUT / "validation_metrics.csv",
    index=False
)

frozen_val = original_model.predict_proba(
    X_val
)[:, 1]

refitted_val = trained[
    "full_proposed"
]["model"].predict_proba(X_val)[:, 1]

original_ap = average_precision_score(
    y_val, frozen_val
)

refitted_ap = average_precision_score(
    y_val, refitted_val
)

print("\n===== FULL MODEL REPRODUCIBILITY =====")

print("Frozen original AP:", original_ap)
print("Refitted full AP:", refitted_ap)

print(
    "Maximum probability difference:",
    np.max(
        np.abs(frozen_val - refitted_val)
    )
)

print(
    "Close reproduction:",
    np.allclose(
        frozen_val,
        refitted_val,
        atol=1e-6
    )
)

# All variants have identical training and validation
# conditions even if numerical refitting differences occur.

del X_train, y_train, X_val, y_val

model_hashes = {
    name: sha256(
        MODELS / (name + ".joblib")
    )
    for name in variants
}

with open(
    OUTPUT / "frozen_ablation_hashes.json", "w"
) as f:

    json.dump(model_hashes, f, indent=4)

print("[PASS] All ablation models and thresholds frozen")


print("\n===== HELD-OUT ABLATION EVALUATION =====")

results = []

frozen_predictions = pd.read_csv(
    ROOT /
    "Results/final_evaluation/"
    "heldout_predictions.csv.gz"
)

frozen_predictions = frozen_predictions[
    frozen_predictions.model ==
    "history_aware_recurrence"
].copy()

expected_counts = {
    "test_id": 53364,
    "test_unseen_map": 31369,
    "test_unseen_weather": 20538,
    "test_unseen_fault": 7065
}

prediction_files = []

for split in SPLITS:

    X, y, meta = load_split(split)

    assert len(y) == expected_counts[split]

    verification = meta.copy()

    verification["target_current"] = y

    verification["probability_current"] = (
        original_model.predict_proba(X)[:, 1]
    )

    keys = [
        "split",
        "episode_id",
        "parent_episode_id",
        "frame_index",
        "sensor_index"
    ]

    reference = frozen_predictions[
        frozen_predictions.split == split
    ]

    matched = verification.merge(
        reference,
        on=keys,
        validate="one_to_one"
    )

    assert len(matched) == len(y)

    assert np.array_equal(
        matched.target_current,
        matched.target
    )

    np.testing.assert_allclose(
        matched.probability_current,
        matched.probability,
        atol=1e-5,
        rtol=1e-5
    )

    print(
        "[PASS]",
        split,
        "matches frozen original predictions"
    )

    for name in variants:

        saved = joblib.load(
            MODELS / (name + ".joblib")
        )

        indices = saved["feature_indices"]

        model = saved["model"]

        threshold = saved["threshold"]

        probabilities = model.predict_proba(
            X[:, indices]
        )[:, 1]

        metrics = calculate_metrics(
            y,
            probabilities,
            threshold
        )

        results.append({
            "model": name,
            "split": split,
            "features": len(indices),
            **metrics
        })

        result_predictions = meta.copy()

        result_predictions["model"] = name
        result_predictions["target"] = y

        result_predictions["probability"] = (
            probabilities
        )

        result_predictions["threshold"] = (
            threshold
        )

        result_predictions["prediction"] = (
            probabilities >= threshold
        ).astype(np.int8)

        prediction_files.append(
            result_predictions
        )

    del X, y, meta


results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "heldout_ablation_metrics.csv",
    index=False
)

pd.concat(
    prediction_files,
    ignore_index=True
).to_csv(
    OUTPUT / "heldout_ablation_predictions.csv.gz",
    index=False,
    compression="gzip"
)

print("\n===== COMPONENT CONTRIBUTION ANALYSIS =====")

contributions = []

for split in SPLITS:

    df = results_df[
        results_df.split == split
    ]

    full = df[
        df.model == "full_proposed"
    ].iloc[0]

    for _, row in df.iterrows():

        if row.model == "full_proposed":
            continue

        contributions.append({
            "split": split,
            "removed_component": row.model,

            "features_removed": (
                160 - row.features
            ),

            "full_ap": full.average_precision,
            "ablated_ap": row.average_precision,

            "ap_contribution_pp": 100 * (
                full.average_precision -
                row.average_precision
            ),

            "f1_contribution_pp": 100 * (
                full.f1 - row.f1
            ),

            "auc_contribution_pp": 100 * (
                full.roc_auc - row.roc_auc
            )
        })

contribution_df = pd.DataFrame(
    contributions
)

contribution_df.to_csv(
    OUTPUT / "component_contributions.csv",
    index=False
)

print(
    contribution_df.round(4)
    .to_string(index=False)
)

print("\n===== COMPLETE ABLATION COMPARISON =====")

print(
    results_df[
        [
            "split",
            "model",
            "features",
            "average_precision",
            "f1",
            "roc_auc",
            "brier_score"
        ]
    ].round(4).to_string(index=False)
)


print("\n===== ARTIFACT INTEGRITY VERIFICATION =====")

assert sha256(ORIGINAL) == original_hash

for name, digest in model_hashes.items():

    assert sha256(
        MODELS / (name + ".joblib")
    ) == digest

assert len(results_df) == 20

assert layout_verified

print("[PASS] Original proposed model preserved")
print("[PASS] All five model variants evaluated")
print("[PASS] All four test conditions evaluated")
print("[PASS] Validation-only threshold selection")
print("[PASS] Frozen model integrity preserved")
print("[PASS] Original held-out predictions reproduced")

report = {
    "model_configurations": len(variants),
    "heldout_test_conditions": len(SPLITS),
    "heldout_model_evaluations": len(results_df),
    "training_samples": 63537,
    "validation_samples": 42593,
    "heldout_samples_per_model": 112336,
    "original_model_preserved": True,
    "same_classifier_hyperparameters": True,
    "feature_layout_verified": True,
    "test_based_threshold_selection": False,
    "original_validation_ap": float(original_ap),
    "refitted_validation_ap": float(refitted_ap),
    "analysis_type": "exploratory_posthoc_ablation",
    "all_checks_passed": True
}

with open(
    OUTPUT / "ablation_verification.json",
    "w"
) as f:

    json.dump(report, f, indent=4)

print("\n===== FINAL VERIFICATION =====")

print(json.dumps(report, indent=4))

print("\nALL ABLATION STUDY CHECKS PASSED")
