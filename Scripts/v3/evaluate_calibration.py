import sys
import json
import hashlib
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import build_features

from risk_calibration import apply_calibration

from sequence_common import select_threshold

DATA = ROOT / "Datasets/processed/research_dataset"
OUT = ROOT / "Results/v3/calibration"
MODELS = ROOT / "Models/v3/calibration"

KEYS = [
    "episode_id",
    "parent_episode_id",
    "frame_index",
    "sensor_index",
    "target"
]

started = time.perf_counter()

print("=" * 65)
print("GROUPED PROBABILITY CALIBRATION")
print("=" * 65)


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


protected = {}

for name in ["gru", "tcn", "transformer", "survival"]:

    for directory in [
        ROOT / "Models/v3" / name,
        ROOT / "Results/v3" / name
    ]:

        for path in directory.rglob("*"):

            if path.is_file():
                protected[path] = digest(path)

print("Protected model and evidence files:", len(protected))

print("\n===== LOADING IDENTICAL VALIDATION TARGETS =====")

reference = pd.read_csv(
    ROOT / "Results/v3/survival/validation_predictions.csv.gz"
)

meta = reference[KEYS].copy()

y = meta["target"].to_numpy(dtype=int)

groups = meta["parent_episode_id"].to_numpy()

assert len(y) == 42593
assert y.sum() == 11471
assert len(np.unique(groups)) == 8

predictions = {
    "survival": reference[
        "probability"
    ].to_numpy(dtype=float)
}

disagreements = {}

for name in ["gru", "tcn", "transformer"]:

    source = pd.read_csv(
        ROOT / "Results/v3" / name /
        "validation_predictions.csv.gz"
    )

    pd.testing.assert_frame_equal(
        source[KEYS].reset_index(drop=True),
        meta.reset_index(drop=True),
        check_dtype=False
    )

    columns = [
        "probability_seed_" + str(seed)
        for seed in [42, 43, 44, 45, 46]
    ]

    probabilities = source[
        columns
    ].to_numpy(dtype=float)

    assert probabilities.shape == (len(y), 5)

    predictions[name] = probabilities.mean(axis=1)

    disagreements[name] = probabilities.std(
        axis=1,
        ddof=1
    )

    print("[PASS] Matched five-seed ensemble:", name)

print("\n===== ORIGINAL MODEL INFERENCE =====")

short = joblib.load(
    ROOT / "Models/baseline_prediction/gradient_boosting.joblib"
)["model"]

full = joblib.load(
    ROOT / "Models/proposed/history_aware_recurrence.joblib"
)["model"]

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

manifest = manifest[
    manifest["split"] == "validation"
].set_index("episode_id")

predictions["short_history"] = np.full(
    len(y), np.nan
)

predictions["proposed_v1"] = np.full(
    len(y), np.nan
)

for index, (episode, positions) in enumerate(
    meta.groupby("episode_id").indices.items(),
    1
):

    assert episode in manifest.index

    row = manifest.loc[episode]

    path = Path(row["observation_path"])

    if not path.is_file():
        path = DATA / path

    with np.load(path, allow_pickle=False) as file:

        x = file["x"]

    frames = meta.iloc[
        positions
    ]["frame_index"].to_numpy(dtype=int)

    sensors = meta.iloc[
        positions
    ]["sensor_index"].to_numpy(dtype=int)

    features = build_features(
        x, frames, sensors,
        include_memory=True
    )

    assert features.shape[1] == 160

    predictions["proposed_v1"][positions] = (
        full.predict_proba(features)[:, 1]
    )

    predictions["short_history"][positions] = (
        short.predict_proba(features[:, :102])[:, 1]
    )

    if index % 10 == 0:

        print(
            "Processed fault episodes:",
            index,
            flush=True
        )

for name, p in predictions.items():

    assert np.isfinite(p).all()
    assert np.all((p >= 0) & (p <= 1))

print("[PASS] Six predictors matched")
print("[PASS] Validation observations only")


def fit_platt(p, labels):

    p = np.clip(p, 1e-6, 1 - 1e-6)

    logits = np.log(
        p / (1 - p)
    ).reshape(-1, 1)

    calibrator = LogisticRegression(
        C=1000.0,
        solver="lbfgs",
        max_iter=1000
    )

    calibrator.fit(logits, labels)

    coefficient = float(
        calibrator.coef_[0, 0]
    )

    # Do not permit reversal of risk rankings.
    if coefficient <= 0:

        return {
            "method": "identity"
        }

    return {
        "method": "platt",
        "coefficient": coefficient,
        "intercept": float(
            calibrator.intercept_[0]
        )
    }


def reliability(labels, p, name, version):

    bins = np.minimum(
        (p * 10).astype(int),
        9
    )

    rows = []

    for index in range(10):

        mask = bins == index

        if not mask.any():
            continue

        mean_probability = float(
            p[mask].mean()
        )

        event_frequency = float(
            labels[mask].mean()
        )

        rows.append({
            "model": name,
            "version": version,
            "bin": index,
            "count": int(mask.sum()),
            "mean_probability": mean_probability,
            "event_frequency": event_frequency,
            "absolute_gap": abs(
                mean_probability - event_frequency
            )
        })

    return rows


def evaluate(labels, p, name, version):

    bins = reliability(
        labels, p, name, version
    )

    ece = sum(
        item["count"] * item["absolute_gap"]
        for item in bins
    ) / len(labels)

    return {
        "model": name,
        "version": version,
        "average_precision": float(
            average_precision_score(labels, p)
        ),
        "roc_auc": float(
            roc_auc_score(labels, p)
        ),
        "brier_score": float(
            brier_score_loss(labels, p)
        ),
        "log_loss": float(
            log_loss(
                labels,
                np.clip(p, 1e-6, 1 - 1e-6)
            )
        ),
        "ece": float(ece)
    }, bins


def bootstrap_brier_difference(labels, raw, calibrated):

    unique_groups = np.unique(groups)

    differences = (
        (raw - labels) ** 2 -
        (calibrated - labels) ** 2
    )

    sums = np.array([
        differences[groups == group].sum()
        for group in unique_groups
    ])

    counts = np.array([
        np.sum(groups == group)
        for group in unique_groups
    ])

    rng = np.random.default_rng(42)

    indices = rng.integers(
        0,
        len(unique_groups),
        size=(5000, len(unique_groups))
    )

    samples = (
        sums[indices].sum(axis=1) /
        counts[indices].sum(axis=1)
    )

    return {
        "brier_improvement": float(
            differences.mean()
        ),
        "ci_lower": float(
            np.quantile(samples, 0.025)
        ),
        "ci_upper": float(
            np.quantile(samples, 0.975)
        )
    }


print("\n===== FOUR-FOLD GROUPED CALIBRATION =====")

splits = list(
    GroupKFold(n_splits=4).split(
        np.zeros(len(y)),
        y,
        groups
    )
)

fold_ids = np.full(len(y), -1, dtype=int)

for fold, (train, valid) in enumerate(splits):

    assert set(
        groups[train]
    ).isdisjoint(
        groups[valid]
    )

    assert np.all(fold_ids[valid] == -1)

    fold_ids[valid] = fold

assert np.all(fold_ids >= 0)

print("[PASS] Parent episode separation across folds")

all_metrics = []
all_bins = []
bootstrap_rows = []
configuration = {}
output_predictions = meta.copy()
uncertainty_rows = []

output_predictions["calibration_fold"] = fold_ids

for name, raw in predictions.items():

    calibrated = np.full(len(y), np.nan)

    for train, valid in splits:

        fitted = fit_platt(
            raw[train],
            y[train]
        )

        calibrated[valid] = apply_calibration(
            raw[valid],
            fitted
        )

    assert np.isfinite(calibrated).all()

    raw_metrics, raw_bins = evaluate(
        y, raw, name, "original"
    )

    cal_metrics, cal_bins = evaluate(
        y, calibrated, name, "cross_fitted_platt"
    )

    all_metrics.extend([
        raw_metrics,
        cal_metrics
    ])

    all_bins.extend(raw_bins)
    all_bins.extend(cal_bins)

    improvement = bootstrap_brier_difference(
        y, raw, calibrated
    )

    improvement["model"] = name

    bootstrap_rows.append(improvement)

    # Select calibration by cross-fitted Brier score.
    # This is a development-only selection criterion.
    use_calibration = (
        cal_metrics["brier_score"] <
        raw_metrics["brier_score"]
    )

    if use_calibration:

        selected = fit_platt(raw, y)

    else:

        selected = {
            "method": "identity"
        }

    selected_oof = (
        calibrated
        if selected["method"] == "platt"
        else raw
    )

    selected["validation_threshold"] = float(
        select_threshold(y, selected_oof)
    )

    selected["selection_split"] = (
        "grouped_validation"
    )

    selected["independent_test_required"] = True

    configuration[name] = selected

    path = MODELS / (name + ".json")

    path.write_text(
        json.dumps(selected, indent=4)
    )

    reloaded = json.loads(
        path.read_text()
    )

    assert np.allclose(
        apply_calibration(raw, selected),
        apply_calibration(raw, reloaded)
    )

    output_predictions[name + "_original"] = raw

    output_predictions[name + "_cross_fitted"] = calibrated

    output_predictions[name + "_selected_oof"] = selected_oof

    print(
        name,
        "| Original Brier:",
        round(raw_metrics["brier_score"], 6),
        "| Calibrated Brier:",
        round(cal_metrics["brier_score"], 6),
        "| Selected:", selected["method"],
        flush=True
    )

    if name in disagreements:

        std = disagreements[name]

        output_predictions[
            name + "_ensemble_std"
        ] = std

        order = np.argsort(std)

        for index, selection in enumerate(
            np.array_split(order, 4)
        ):

            uncertainty_rows.append({
                "model": name,
                "disagreement_quartile": index + 1,
                "samples": len(selection),
                "mean_disagreement": float(
                    std[selection].mean()
                ),
                "mean_squared_error": float(
                    np.mean(
                        (raw[selection] - y[selection]) ** 2
                    )
                )
            })

print("\n===== CALIBRATION RESULTS =====")

metrics = pd.DataFrame(all_metrics)

print(metrics.round(6).to_string(index=False))

metrics.to_csv(
    OUT / "calibration_metrics.csv",
    index=False
)

pd.DataFrame(all_bins).to_csv(
    OUT / "reliability_diagram_data.csv",
    index=False
)

pd.DataFrame(bootstrap_rows).to_csv(
    OUT / "paired_brier_bootstrap.csv",
    index=False
)

pd.DataFrame(uncertainty_rows).to_csv(
    OUT / "ensemble_uncertainty.csv",
    index=False
)

output_predictions.to_csv(
    OUT / "calibration_predictions.csv.gz",
    index=False,
    compression="gzip"
)

(MODELS / "calibration_config.json").write_text(
    json.dumps(configuration, indent=4)
)

print("\n===== FINAL INTEGRITY VERIFICATION =====")

for path, previous_hash in protected.items():

    assert digest(path) == previous_hash, str(path)

print("[PASS] Previous V3 artifacts unchanged")

print("[PASS] Calibration checkpoints saved and verified")

verification = {
    "completed_implementation_step": 57,
    "calibrated_predictors": len(predictions),
    "validation_targets": len(y),
    "independent_parent_episodes": len(np.unique(groups)),
    "grouped_cross_validation_folds": 4,
    "bootstrap_replicates": 5000,
    "bootstrap_unit": "parent_episode",
    "selected_calibration_methods": {
        key: value["method"]
        for key, value in configuration.items()
    },
    "calibration_metrics": [
        "brier_score",
        "log_loss",
        "expected_calibration_error",
        "average_precision",
        "roc_auc"
    ],
    "uncertainty_measure": "five_seed_ensemble_disagreement",
    "uncertainty_is_validated_confidence_interval": False,
    "base_models_selected_on_same_validation_dataset": True,
    "calibration_evaluation": "development_only_grouped_cross_fit",
    "independent_final_testing_required": True,
    "heldout_test_loaded": False,
    "original_model_weights_modified": False,
    "previous_v3_artifacts_preserved": True,
    "all_implementation_checks_passed": True,
    "execution_seconds": time.perf_counter() - started
}

(OUT / "verification.json").write_text(
    json.dumps(verification, indent=4)
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 57 CALIBRATION COMPLETED SUCCESSFULLY")
print("=" * 65)
