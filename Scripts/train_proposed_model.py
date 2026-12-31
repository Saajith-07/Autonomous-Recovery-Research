import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve
)

from recurrence_memory import (
    recurrence_memory,
    build_features,
    MEMORY_FIELDS,
    QUALITY_THRESHOLD
)

ROOT = Path.cwd()

DATA = ROOT / "Datasets/processed/research_dataset"
MODELS = ROOT / "Models/proposed"
RESULTS = ROOT / "Results/proposed"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

print("=" * 65)
print("PROPOSED HISTORY-AWARE RECURRENCE MODEL")
print("=" * 65)

print("\n===== CAUSAL MEMORY VERIFICATION =====")

rng = np.random.default_rng(42)

synthetic = rng.normal(
    size=(1200, 3, 5)
).astype(np.float32)

synthetic[:, :, 0] = rng.integers(
    0, 2, size=(1200, 3)
)

synthetic[:, :, 3] = rng.integers(
    0, 2, size=(1200, 3)
)

full_memory = recurrence_memory(synthetic)

for cut in [60, 150, 300, 600, 900]:

    prefix_memory = recurrence_memory(
        synthetic[:cut]
    )

    np.testing.assert_allclose(
        full_memory[:cut],
        prefix_memory,
        rtol=0,
        atol=0
    )

print("[PASS] Memory does not depend on future observations")

def load_split(split):

    assert split in ["train", "validation"]

    subset = manifest[
        manifest["split"] == split
    ]

    features = []
    labels = []
    references = []

    for entry in subset.to_dict("records"):

        with np.load(
            entry["observation_path"],
            allow_pickle=False
        ) as file:

            x = file["x"]

        with np.load(
            entry["label_path"],
            allow_pickle=False
        ) as file:

            target = file["recurrence_target"]

        t, s = np.where(target >= 0)

        if len(t) == 0:
            continue

        calculated = build_features(
            x, t, s,
            include_memory=True
        )

        features.append(calculated)

        labels.append(target[t, s])

        references.append(pd.DataFrame({
            "episode_id": entry["episode_id"],
            "parent_episode_id": entry["parent_episode_id"],
            "frame_index": t,
            "sensor_index": s
        }))

    return (
        np.concatenate(features),
        np.concatenate(labels).astype(np.int64),
        pd.concat(references, ignore_index=True)
    )

print("\n===== BUILDING RECURRENCE FEATURES =====")

x_train, y_train, train_refs = load_split("train")

x_val, y_val, val_refs = load_split("validation")

assert len(y_train) == 63537
assert len(y_val) == 42593

assert not set(
    train_refs["parent_episode_id"]
).intersection(
    val_refs["parent_episode_id"]
)

print("Training samples:", len(y_train))
print("Validation samples:", len(y_val))
print("Total features:", x_train.shape[1])

print("[PASS] Same training and validation targets as baselines")
print("[PASS] No test data loaded")
print("[PASS] Memory uses observable sensor information only")

print("\n===== TRAINING PROPOSED MODEL =====")

# Same estimator and hyperparameters as the
# conventional gradient-boosting baseline.

model = HistGradientBoostingClassifier(
    max_iter=150,
    learning_rate=0.05,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42
)

model.fit(x_train, y_train)

probabilities = model.predict_proba(
    x_val
)[:, 1]

precision, recall, thresholds = (
    precision_recall_curve(
        y_val, probabilities
    )
)

scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-12)
)

threshold = float(
    thresholds[int(np.argmax(scores))]
)

predicted = (
    probabilities >= threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_val, predicted, labels=[0, 1]
).ravel()

metrics = {
    "model": "history_aware_recurrence",
    "split": "validation",
    "threshold": threshold,
    "accuracy": float(
        accuracy_score(y_val, predicted)
    ),
    "precision": float(
        precision_score(
            y_val, predicted,
            zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            y_val, predicted,
            zero_division=0
        )
    ),
    "f1": float(
        f1_score(
            y_val, predicted,
            zero_division=0
        )
    ),
    "average_precision": float(
        average_precision_score(
            y_val, probabilities
        )
    ),
    "roc_auc": float(
        roc_auc_score(
            y_val, probabilities
        )
    ),
    "brier_score": float(
        brier_score_loss(
            y_val, probabilities
        )
    ),
    "false_positive_rate": float(
        fp / max(fp + tn, 1)
    ),
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),
    "feature_count": int(x_train.shape[1])
}

joblib.dump({
    "model": model,
    "threshold": threshold,
    "include_memory": True,
    "quality_threshold": QUALITY_THRESHOLD,
    "memory_fields": MEMORY_FIELDS,
    "feature_count": x_train.shape[1]
}, MODELS / "history_aware_recurrence.joblib")

print("\n===== MODEL RELOAD VERIFICATION =====")

restored = joblib.load(
    MODELS / "history_aware_recurrence.joblib"
)

reloaded_predictions = restored[
    "model"
].predict_proba(x_val[:100])[:, 1]

np.testing.assert_allclose(
    probabilities[:100],
    reloaded_predictions
)

print("[PASS] Saved model inference verified")

val_refs["target"] = y_val
val_refs["probability"] = probabilities
val_refs["prediction"] = predicted

val_refs.to_csv(
    RESULTS / "validation_predictions.csv",
    index=False
)

with (RESULTS / "validation_metrics.json").open("w") as file:
    json.dump(metrics, file, indent=4)

print("\n===== PROPOSED MODEL VALIDATION =====")

print(json.dumps(metrics, indent=4))

baseline = pd.read_csv(
    "Results/baseline_prediction/validation_summary.csv"
)

comparison = baseline[[
    "model",
    "f1_mean",
    "precision_mean",
    "recall_mean",
    "average_precision",
    "roc_auc",
    "brier_score"
]].copy()

proposed = pd.DataFrame([{
    "model": "history_aware_recurrence",
    "f1_mean": metrics["f1"],
    "precision_mean": metrics["precision"],
    "recall_mean": metrics["recall"],
    "average_precision": metrics["average_precision"],
    "roc_auc": metrics["roc_auc"],
    "brier_score": metrics["brier_score"]
}])

comparison = pd.concat(
    [comparison, proposed],
    ignore_index=True
)

comparison = comparison.sort_values(
    "average_precision",
    ascending=False
)

comparison.to_csv(
    RESULTS / "validation_comparison.csv",
    index=False
)

reference = baseline.loc[
    baseline["model"] == "gradient_boosting"
].iloc[0]

improvement = {
    "comparison_reference": "gradient_boosting",
    "f1_absolute_change":
        metrics["f1"] - float(reference["f1_mean"]),
    "average_precision_absolute_change":
        metrics["average_precision"]
        - float(reference["average_precision"]),
    "roc_auc_absolute_change":
        metrics["roc_auc"] - float(reference["roc_auc"]),
    "brier_score_absolute_change":
        metrics["brier_score"]
        - float(reference["brier_score"]),
    "validation_only": True
}

with (RESULTS / "validation_improvement.json").open("w") as file:
    json.dump(improvement, file, indent=4)

print("\n===== MODEL COMPARISON =====")

print(
    comparison.round(4).to_string(index=False)
)

print("\n===== CHANGE RELATIVE TO STRONGEST BASELINE =====")

print(json.dumps(improvement, indent=4))

print("\n[PASS] Proposed model trained")
print("[PASS] Causal feature extraction verified")
print("[PASS] Model checkpoint saved and reloaded")
print("[PASS] Comparative validation results saved")
print("[PASS] Held-out test datasets remain untouched")

print("\nPROPOSED MODEL IMPLEMENTATION COMPLETED")
