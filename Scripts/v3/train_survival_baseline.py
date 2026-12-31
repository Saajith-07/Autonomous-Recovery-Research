import sys
import json
import time
import hashlib

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.special import expit

from sklearn.preprocessing import StandardScaler

from sequence_common import (
    load_sequences,
    select_threshold,
    calculate_metrics
)

from survival_predictor import (
    make_covariates,
    predict_risk,
    HORIZON,
    INTERVALS,
    WIDTHS
)

ROOT = Path.cwd()

DATA = ROOT / "Datasets/processed/research_dataset"
OUT = ROOT / "Results/v3/survival"
MODEL_DIR = ROOT / "Models/v3/survival"

REGULARIZATION = 0.0001

started = time.perf_counter()


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


print("=" * 65)
print("DISCRETE-TIME SENSOR FAILURE SURVIVAL BASELINE")
print("=" * 65)

print("\n===== PROTECTING PREVIOUS NEURAL MODELS =====")

protected = {}

for name in ["gru", "tcn", "transformer"]:

    for directory in [
        ROOT / "Models/v3" / name,
        ROOT / "Results/v3" / name
    ]:

        for path in directory.rglob("*"):

            if path.is_file():
                protected[path] = digest(path)

assert len(protected) > 0

print("Protected neural artifacts:", len(protected))


def resolve_path(value):

    value = Path(str(value))

    candidates = [
        value,
        ROOT / value,
        DATA / value
    ]

    for path in candidates:

        if path.is_file():
            return path

    raise FileNotFoundError(str(value))


def load_split(split):

    assert split in ["train", "validation"]

    dataset, meta = load_sequences(split)

    windows, sensors, targets = dataset.tensors

    x = windows.detach().cpu().numpy()

    y = targets.detach().cpu().numpy().reshape(-1).astype(int)

    meta = meta.reset_index(drop=True)

    indices = meta["sensor_index"].to_numpy(
        dtype=int
    )

    assert len(x) == len(y) == len(meta)

    assert np.array_equal(
        y,
        meta["target"].to_numpy(dtype=int)
    )

    manifest = pd.read_csv(
        DATA / "dataset_manifest.csv"
    )

    manifest = manifest[
        manifest["split"] == split
    ].set_index("episode_id")

    duration = np.full(
        len(meta), HORIZON,
        dtype=int
    )

    event = np.zeros(
        len(meta), dtype=int
    )

    for episode, positions in meta.groupby(
        "episode_id"
    ).indices.items():

        assert episode in manifest.index

        row = manifest.loc[episode]

        path = resolve_path(row["label_path"])

        with np.load(path, allow_pickle=False) as labels:

            onset = labels["failure_onset"]

        assert onset.ndim == 2
        assert onset.shape[1] == 3

        frames = meta.iloc[
            positions
        ]["frame_index"].to_numpy(dtype=int)

        sensor = indices[positions]

        future_frames = (
            frames[:, None] +
            np.arange(1, HORIZON + 1)[None, :]
        )

        assert future_frames.max() < len(onset)

        future_onsets = onset[
            future_frames,
            sensor[:, None]
        ].astype(bool)

        occurred = future_onsets.any(axis=1)

        first_onset = (
            future_onsets.argmax(axis=1) + 1
        )

        duration[positions] = np.where(
            occurred,
            first_onset,
            HORIZON
        )

        event[positions] = occurred.astype(int)

    assert np.array_equal(event, y), (
        "Event-time reconstruction does not match "
        "the original recurrence prediction targets."
    )

    features = make_covariates(x, indices)

    print(
        "[PASS]", split,
        "| Targets:", len(y),
        "| Events:", event.sum(),
        "| Covariates:", features.shape[1],
        "| Right-censored:", (1 - event).sum(),
        flush=True
    )

    return features, y, duration, event, meta


print("\n===== RECONSTRUCTING TIME-TO-EVENT TARGETS =====")

train_x, train_y, durations, events, train_meta = (
    load_split("train")
)

valid_x, valid_y, valid_durations, valid_events, valid_meta = (
    load_split("validation")
)

assert len(train_y) == 63537
assert len(valid_y) == 42593
assert train_y.sum() == 17324
assert valid_y.sum() == 11471

assert set(
    train_meta["parent_episode_id"]
).isdisjoint(
    valid_meta["parent_episode_id"]
)

print("[PASS] Original prediction targets preserved")
print("[PASS] Independent parent episode separation")

scaler = StandardScaler()

z = scaler.fit_transform(train_x)

p = z.shape[1]

starts = np.concatenate([
    [0], INTERVALS[:-1]
])

exposure = np.clip(
    durations[:, None] - starts[None, :],
    0,
    WIDTHS[None, :]
).astype(np.float64)

event_bins = (
    (durations[:, None] > starts[None, :]) &
    (durations[:, None] <= INTERVALS[None, :]) &
    (events[:, None] == 1)
).astype(np.float64)

assert np.array_equal(
    exposure.sum(axis=1),
    durations
)

assert np.array_equal(
    event_bins.sum(axis=1),
    events
)

normalizer = exposure.sum()

print("\n===== FITTING DISCRETE-TIME HAZARD MODEL =====")


def objective(parameters):

    intercepts = parameters[:4]
    coefficients = parameters[4:]

    eta = (
        z @ coefficients
    )[:, None] + intercepts[None, :]

    negative_log_likelihood = (
        exposure * np.logaddexp(0.0, eta) -
        event_bins * eta
    ).sum() / normalizer

    penalty = (
        0.5 * REGULARIZATION *
        np.dot(coefficients, coefficients)
    )

    residual = (
        exposure * expit(eta) -
        event_bins
    ) / normalizer

    gradient = np.concatenate([
        residual.sum(axis=0),
        z.T @ residual.sum(axis=1) +
        REGULARIZATION * coefficients
    ])

    return (
        negative_log_likelihood + penalty,
        gradient
    )


initial = np.zeros(p + 4)

initial[:4] = -4.0

fit = minimize(
    objective,
    initial,
    method="L-BFGS-B",
    jac=True,
    options={
        "maxiter": 1000,
        "ftol": 1e-10,
        "gtol": 1e-7
    }
)

print("Optimizer:", fit.message)
print("Iterations:", fit.nit)

assert fit.success, str(fit.message)
assert np.isfinite(fit.x).all()

model = {
    "architecture": "discrete_time_logistic_hazard",
    "scaler": scaler,
    "intercepts": fit.x[:4],
    "coefficients": fit.x[4:],
    "interval_end_frames": INTERVALS.tolist(),
    "interval_widths": WIDTHS.tolist(),
    "forecast_horizon_frames": HORIZON,
    "history_frames": 60,
    "regularization": REGULARIZATION
}

print("[PASS] Hazard likelihood optimization converged")

print("\n===== VALIDATION PREDICTION =====")

from scipy.special import log_expit

valid_z = scaler.transform(valid_x)

eta = (
    valid_z @ model["coefficients"]
)[:, None] + model["intercepts"][None, :]

hazards = expit(eta)

survival = np.exp(
    np.cumsum(
        log_expit(-eta) * WIDTHS,
        axis=1
    )
)

probabilities = -np.expm1(
    (log_expit(-eta) * WIDTHS).sum(axis=1)
)

assert np.all(np.isfinite(probabilities))
assert np.all((probabilities >= 0) & (probabilities <= 1))
assert np.all(np.diff(survival, axis=1) <= 1e-12)

print("[PASS] Valid probabilities")
print("[PASS] Survival probability decreases over time")

threshold = float(
    select_threshold(valid_y, probabilities)
)

metrics = calculate_metrics(
    valid_y,
    probabilities,
    threshold
)

metrics = {
    key: float(value)
    for key, value in metrics.items()
}

model["threshold"] = threshold

checkpoint = MODEL_DIR / "discrete_time_hazard.joblib"

joblib.dump(model, checkpoint)

reloaded = joblib.load(checkpoint)

# Verify the complete reusable inference function.
dataset, reload_meta = load_sequences("validation")

sample_count = min(128, len(valid_y))

sample = dataset.tensors[0][
    :sample_count
].cpu().numpy()

sample_sensors = valid_meta[
    "sensor_index"
].to_numpy(dtype=int)[:sample_count]

reload_probs = predict_risk(
    reloaded, sample, sample_sensors
)

assert np.allclose(
    reload_probs,
    probabilities[:sample_count],
    atol=1e-10,
    rtol=1e-8
)

print("[PASS] Saved model inference verified")

metrics.update({
    "model": "discrete_time_survival",
    "threshold": threshold,
    "training_runs": 1,
    "training_seconds": time.perf_counter() - started
})

print(json.dumps(metrics, indent=4))

pd.DataFrame([metrics]).to_csv(
    OUT / "validation_metrics.csv",
    index=False
)

predictions = valid_meta.copy()

predictions["probability"] = probabilities
predictions["event_duration_frames"] = valid_durations
predictions["event_observed"] = valid_events

for i, endpoint in enumerate(INTERVALS):

    predictions[
        "survival_at_frame_" + str(endpoint)
    ] = survival[:, i]

    predictions[
        "hazard_interval_" + str(i + 1)
    ] = hazards[:, i]

predictions.to_csv(
    OUT / "validation_predictions.csv.gz",
    index=False,
    compression="gzip"
)

print("\n===== MATCHED BASELINE COMPARISON =====")

comparison = []

for name in ["gru", "tcn", "transformer"]:

    directory = ROOT / "Results/v3" / name

    reference = pd.read_csv(
        directory / "validation_predictions.csv.gz"
    )

    keys = [
        "episode_id",
        "parent_episode_id",
        "frame_index",
        "sensor_index",
        "target"
    ]

    pd.testing.assert_frame_equal(
        reference[keys].reset_index(drop=True),
        valid_meta[keys].reset_index(drop=True),
        check_dtype=False
    )

    scores = pd.read_csv(
        directory / "seed_metrics.csv"
    )

    comparison.append({
        "model": name,
        "runs": len(scores),
        "accuracy": scores["accuracy"].mean(),
        "f1": scores["f1"].mean(),
        "average_precision": scores["average_precision"].mean(),
        "roc_auc": scores["roc_auc"].mean(),
        "brier_score": scores["brier_score"].mean()
    })

comparison.append({
    "model": "discrete_time_survival",
    "runs": 1,
    "accuracy": metrics["accuracy"],
    "f1": metrics["f1"],
    "average_precision": metrics["average_precision"],
    "roc_auc": metrics["roc_auc"],
    "brier_score": metrics["brier_score"]
})

comparison = pd.DataFrame(comparison)

comparison = comparison.sort_values(
    "average_precision",
    ascending=False
)

comparison.to_csv(
    OUT / "survival_neural_comparison.csv",
    index=False
)

print(comparison.round(6).to_string(index=False))

print("\n===== FINAL INTEGRITY VERIFICATION =====")

for path, original_hash in protected.items():

    assert digest(path) == original_hash, str(path)

print("[PASS] All previous neural artifacts unchanged")

verification = {
    "completed_implementation_step": 56,
    "training_targets": len(train_y),
    "validation_targets": len(valid_y),
    "training_events": int(train_y.sum()),
    "validation_events": int(valid_y.sum()),
    "training_runs": 1,
    "hazard_intervals": 4,
    "forecast_horizon_frames": 20,
    "right_censoring_at_horizon": True,
    "event_time_labels_verified": True,
    "training_only_normalization": True,
    "optimizer_converged": True,
    "checkpoint_reload_verified": True,
    "checkpoint_sha256": digest(checkpoint),
    "validation_metrics": metrics,
    "identical_validation_targets": True,
    "heldout_test_loaded": False,
    "previous_neural_artifacts_unchanged": True,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(verification, indent=4)
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 56 SURVIVAL BASELINE COMPLETED SUCCESSFULLY")
print("=" * 65)
