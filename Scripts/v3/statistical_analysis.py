import sys
import ast
import math
import json
import time
import hashlib

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader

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

from survival_predictor import predict_risk

from sequence_common import (
    load_sequences,
    predict_probabilities
)

OUT = ROOT / "Results/v3/statistical_analysis"

LIVE = ROOT / "Results/v3/vehicle_trials"

PROTOCOL = ROOT / "Results/v3/independent_protocol"

BASELINE = "short_history_predictive"

V1 = "proposed_risk_aware"

V3 = "proposed_v3"

POLICIES = [BASELINE, V1, V3]

DISPLAY_NAMES = {
    BASELINE: "short_history",
    V1: "proposed_v1",
    V3: "proposed_v3"
}

SENSORS = ["camera", "lidar", "radar"]

REPLICATES = 5000
HISTORY = 60
HORIZON = 20
RECOVERY = 5

started = time.perf_counter()

rng = np.random.default_rng(42)

torch.set_num_threads(4)

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


print("=" * 65)
print("INDEPENDENT STATISTICAL RESEARCH ANALYSIS")
print("=" * 65)

print("Inference device:", device)

print("\n===== FROZEN EXPERIMENT VERIFICATION =====")

verification = json.loads(
    (LIVE / "verification.json").read_text()
)

assert verification["all_technical_checks_passed"]

assert verification["completed_trials"] == 168

frozen = json.loads(
    (PROTOCOL / "frozen_protocol.json").read_text()
)

for path, expected in frozen["protected_hashes"].items():

    assert digest(ROOT / path) == expected, path

live_artifacts = json.loads(
    (LIVE / "live_artifacts.json").read_text()
)

for path, expected in live_artifacts.items():

    assert digest(ROOT / path) == expected, path

summary = pd.read_csv(
    LIVE / "trial_summary.csv"
)

manifest = pd.read_csv(
    PROTOCOL / "trial_manifest.csv"
)

assert len(summary) == 168

assert summary["trial_id"].is_unique

assert set(summary["trial_id"]) == set(
    manifest["trial_id"]
)

assert summary["control_steps"].sum() == 100800

assert (
    summary.groupby(
        "scenario_id"
    )["policy"].nunique() == 3
).all()

assert (
    summary.groupby(
        "scenario_id"
    )["route_hash"].nunique() == 1
).all()

print("[PASS] All 168 trials and 56 matched routes")

scenario_ids = sorted(
    summary["scenario_id"].unique()
)

assert len(scenario_ids) == 56

bootstrap_indices = rng.integers(
    0, 56,
    size=(REPLICATES, 56)
)

permutation_signs = rng.choice(
    [-1, 1],
    size=(10000, 56)
)


def holm(pvalues):

    pvalues = np.asarray(
        pvalues, dtype=float
    )

    order = np.argsort(pvalues)

    adjusted = np.empty_like(pvalues)

    maximum = 0.0

    for rank, index in enumerate(order):

        value = (
            len(pvalues) - rank
        ) * pvalues[index]

        maximum = max(maximum, value)

        adjusted[index] = min(1.0, maximum)

    return adjusted


def paired_stats(differences):

    differences = np.asarray(
        differences, dtype=float
    )

    assert len(differences) == 56

    observed = float(
        differences.mean()
    )

    sampled = differences[
        bootstrap_indices
    ].mean(axis=1)

    permuted = (
        permutation_signs *
        differences[None, :]
    ).mean(axis=1)

    pvalue = (
        1 + np.sum(
            np.abs(permuted) >=
            abs(observed) - 1e-12
        )
    ) / (len(permuted) + 1)

    return {
        "mean_paired_difference": observed,
        "ci_lower": float(
            np.quantile(sampled, 0.025)
        ),
        "ci_upper": float(
            np.quantile(sampled, 0.975)
        ),
        "permutation_p": float(pvalue)
    }


print("\n===== VEHICLE PERFORMANCE COMPARISON =====")

vehicle_rows = []

for policy in POLICIES:

    group = summary[
        summary["policy"] == policy
    ]

    restorations = int(
        group["evaluable_restorations"].sum()
    )

    premature = int(
        group["premature_restorations"].sum()
    )

    vehicle_rows.append({
        "policy": DISPLAY_NAMES[policy],
        "independent_routes": len(group),
        "completed_routes":
            int(group["route_completed"].sum()),
        "collision_free_routes":
            int(group["collision_free_completion"].sum()),
        "collision_trials":
            int(group["collision_incident"].sum()),
        "mean_route_progress":
            group["route_progress"].mean(),
        "mean_distance_m":
            group["distance_m"].mean(),
        "mean_normal_rate":
            group["normal_rate"].mean(),
        "mean_fallback_rate":
            group["fallback_rate"].mean(),
        "unsafe_injected_frames":
            group["unsafe_injected_frames"].sum(),
        "healthy_withheld_frames":
            group[
                "observably_healthy_withheld_frames"
            ].sum(),
        "evaluable_restorations": restorations,
        "premature_restorations": premature,
        "premature_restoration_rate":
            premature / restorations
            if restorations else np.nan,
        "mean_roundtrip_latency_ms":
            group["mean_latency_ms"].mean(),
        "mean_trial_p95_latency_ms":
            group["p95_latency_ms"].mean()
    })

vehicle = pd.DataFrame(vehicle_rows)

vehicle.to_csv(
    OUT / "vehicle_comparison.csv",
    index=False
)

print(vehicle.round(5).to_string(index=False))

print("\n===== PAIRED STATISTICAL COMPARISONS =====")

pairs = [
    (V3, BASELINE),
    (V3, V1),
    (V1, BASELINE)
]

metrics = [
    "route_progress",
    "route_completed",
    "collision_free_completion",
    "collision_incident",
    "distance_m",
    "normal_rate",
    "fallback_rate",
    "unsafe_injected_frames",
    "observably_healthy_withheld_frames",
    "evaluable_restorations",
    "premature_restorations",
    "mean_latency_ms",
    "p95_latency_ms"
]

statistical_rows = []

for metric in metrics:

    table = summary.pivot(
        index="scenario_id",
        columns="policy",
        values=metric
    ).reindex(scenario_ids)

    assert not table.isna().any().any()

    for proposed, baseline in pairs:

        differences = (
            table[proposed].astype(float) -
            table[baseline].astype(float)
        ).to_numpy()

        result = paired_stats(differences)

        statistical_rows.append({
            "proposed": DISPLAY_NAMES[proposed],
            "baseline": DISPLAY_NAMES[baseline],
            "metric": metric,
            **result
        })

statistics = pd.DataFrame(statistical_rows)

statistics["holm_adjusted_p"] = np.nan

primary = (
    statistics["metric"] == "route_progress"
)

statistics.loc[
    primary, "holm_adjusted_p"
] = holm(
    statistics.loc[primary, "permutation_p"]
)

statistics["analysis_scope"] = np.where(
    primary,
    "primary",
    "exploratory_secondary"
)

statistics.to_csv(
    OUT / "paired_vehicle_statistics.csv",
    index=False
)

print(
    statistics[primary]
    .round(6)
    .to_string(index=False)
)

print("\n===== RESTORATION RATE CONFIDENCE INTERVALS =====")

rate_rows = []

for proposed, baseline in pairs:

    a = (
        summary[summary["policy"] == proposed]
        .set_index("scenario_id")
        .reindex(scenario_ids)
    )

    b = (
        summary[summary["policy"] == baseline]
        .set_index("scenario_id")
        .reindex(scenario_ids)
    )

    an = a["premature_restorations"].to_numpy()
    ad = a["evaluable_restorations"].to_numpy()

    bn = b["premature_restorations"].to_numpy()
    bd = b["evaluable_restorations"].to_numpy()

    if ad.sum() == 0 or bd.sum() == 0:
        continue

    den_a = ad[bootstrap_indices].sum(axis=1)

    den_b = bd[bootstrap_indices].sum(axis=1)

    valid = (den_a > 0) & (den_b > 0)

    differences = (
        an[bootstrap_indices].sum(axis=1)[valid] /
        den_a[valid] -
        bn[bootstrap_indices].sum(axis=1)[valid] /
        den_b[valid]
    )

    rate_rows.append({
        "proposed": DISPLAY_NAMES[proposed],
        "baseline": DISPLAY_NAMES[baseline],
        "pooled_rate_difference":
            an.sum() / ad.sum() -
            bn.sum() / bd.sum(),
        "ci_lower":
            np.quantile(differences, 0.025),
        "ci_upper":
            np.quantile(differences, 0.975),
        "valid_bootstrap_replicates":
            int(valid.sum())
    })

pd.DataFrame(rate_rows).to_csv(
    OUT / "restoration_rate_bootstrap.csv",
    index=False
)

print("\n===== VERIFYING RAW LIVE EVIDENCE =====")

summary_index = summary.set_index("trial_id")

audit = []

for index, row in enumerate(
    manifest.to_dict("records"),
    1
):

    folder = LIVE / row["trial_id"]

    saved = summary_index.loc[
        row["trial_id"]
    ]

    assert digest(
        folder / "live_trace.jsonl"
    ) == saved["trace_sha256"]

    assert digest(
        folder / "results.json"
    ) == saved["results_sha256"]

    audit.append({
        "trial_id": row["trial_id"],
        "trace_verified": True,
        "summary_verified": True
    })

    if index % 30 == 0:

        print(
            "[PASS] Verified traces:",
            index, "/ 168",
            flush=True
        )

pd.DataFrame(audit).to_csv(
    OUT / "source_evidence_audit.csv",
    index=False
)

print("\n===== MATCHED PREDICTION DATASET =====")

short_model = joblib.load(
    ROOT / "Models/baseline_prediction/gradient_boosting.joblib"
)["model"]

full_model = joblib.load(
    ROOT / "Models/proposed/history_aware_recurrence.joblib"
)["model"]

calibration = json.loads(
    (
        ROOT /
        "Models/v3/calibration/proposed_v1.json"
    ).read_text()
)

survival_path = (
    ROOT / "Models/v3/survival/discrete_time_hazard.joblib"
)

survival_verification = json.loads(
    (
        ROOT /
        "Results/v3/survival/verification.json"
    ).read_text()
)

assert digest(survival_path) == (
    survival_verification["checkpoint_sha256"]
)

survival = joblib.load(survival_path)

references = manifest[
    manifest["policy"] == BASELINE
]

assert len(references) == 56

prediction_rows = []
window_parts = []
sensor_parts = []
target_parts = []

for index, entry in enumerate(
    references.to_dict("records"),
    1
):

    trace = LIVE / entry["trial_id"] / "live_trace.jsonl"

    rows = [
        json.loads(line)
        for line in trace.read_text().splitlines()
    ]

    x = np.array([
        row["response"]["normalized_observation"]
        for row in rows
    ], dtype=np.float32)

    assert x.shape == (600, 3, 5)

    assert np.isfinite(x).all()

    schedule_path = ROOT / entry["fault_schedule_path"]

    assert digest(schedule_path) == (
        entry["fault_schedule_sha256"]
    )

    active = pd.read_csv(
        schedule_path
    )[SENSORS].to_numpy(dtype=bool)

    previous = np.vstack([
        np.zeros((1, 3), dtype=bool),
        active[:-1]
    ])

    onset = active & ~previous

    seen_fault = np.zeros(3, dtype=bool)

    healthy_streak = np.zeros(3, dtype=int)

    frames = []
    sensors = []
    targets = []

    for t in range(len(x)):

        seen_fault |= active[t]

        healthy_streak = np.where(
            active[t],
            0,
            healthy_streak + 1
        )

        if t < HISTORY - 1:
            continue

        if t + HORIZON >= len(x):
            continue

        for sensor in range(3):

            eligible = (
                seen_fault[sensor]
                and not active[t, sensor]
                and healthy_streak[sensor] >= RECOVERY
            )

            if not eligible:
                continue

            target = int(
                onset[
                    t + 1:t + HORIZON + 1,
                    sensor
                ].any()
            )

            frames.append(t)
            sensors.append(sensor)
            targets.append(target)

    t = np.asarray(frames, dtype=int)

    s = np.asarray(sensors, dtype=int)

    y = np.asarray(targets, dtype=int)

    assert len(y) > 0

    features = build_features(
        x, t, s,
        include_memory=True
    )

    short_p = short_model.predict_proba(
        features[:, :102]
    )[:, 1]

    full_p = full_model.predict_proba(
        features
    )[:, 1]

    calibrated_p = apply_calibration(
        full_p,
        calibration
    )

    windows = x.reshape(600, 15)[
        t[:, None] +
        np.arange(-59, 1)[None, :]
    ].astype(np.float32)

    survival_p = predict_risk(
        survival,
        windows,
        s
    )

    frame = pd.DataFrame({
        "scenario_id": entry["scenario_id"],
        "fault_family": entry["fault_family"],
        "frame_index": t,
        "sensor_index": s,
        "target": y,
        "short_history": short_p,
        "proposed_v1": full_p,
        "proposed_v3": calibrated_p,
        "survival": survival_p
    })

    prediction_rows.append(frame)

    window_parts.append(windows)
    sensor_parts.append(s)
    target_parts.append(y)

    if index % 10 == 0:

        print(
            "[PASS] Prepared matched trajectories:",
            index, "/ 56",
            flush=True
        )

predictions = pd.concat(
    prediction_rows,
    ignore_index=True
)

X = np.concatenate(window_parts)

sensor_indices = np.concatenate(sensor_parts)

targets = np.concatenate(target_parts)

assert np.array_equal(
    targets,
    predictions["target"].to_numpy()
)

print("Independent prediction targets:", len(targets))

print("Positive recurrence targets:", targets.sum())

print("[PASS] All predictors use common reference observations")

print("\n===== INDEPENDENT NEURAL BASELINE EVALUATION =====")

validation_dataset, validation_meta = load_sequences(
    "validation"
)

_, validation_sensors, validation_targets = (
    validation_dataset.tensors
)

sample_size = 256

validation_sample = TensorDataset(*[
    tensor[:sample_size]
    for tensor in validation_dataset.tensors
])

validation_loader = DataLoader(
    validation_sample,
    batch_size=256,
    shuffle=False
)

if (
    validation_sensors.ndim == 2
    and validation_sensors.shape[1] == 3
):

    S = torch.as_tensor(
        np.eye(3)[sensor_indices],
        dtype=validation_sensors.dtype
    )

elif validation_sensors.ndim == 1:

    S = torch.as_tensor(
        sensor_indices,
        dtype=validation_sensors.dtype
    )

elif (
    validation_sensors.ndim == 2
    and validation_sensors.shape[1] == 1
):

    S = torch.as_tensor(
        sensor_indices[:, None],
        dtype=validation_sensors.dtype
    )

else:

    raise AssertionError(
        "Unknown sensor encoding"
    )

Y = torch.as_tensor(
    targets,
    dtype=validation_targets.dtype
)

if validation_targets.ndim == 2:

    Y = Y.reshape(-1, 1)

test_dataset = TensorDataset(
    torch.from_numpy(X),
    S,
    Y
)

test_loader = DataLoader(
    test_dataset,
    batch_size=256,
    shuffle=False
)

source_paths = {
    "gru": ROOT / "Scripts/v3/train_gru_baseline.py",
    "tcn": ROOT / "Scripts/v3/train_tcn_optimized.py",
    "transformer":
        ROOT / "Scripts/v3/train_transformer_baseline.py"
}


def load_classes(path):

    tree = ast.parse(
        path.read_text()
    )

    definitions = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef)
    ]

    namespace = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "np": np,
        "math": math,
        "HISTORY": 60,
        "HORIZON": 20
    }

    for node in tree.body:

        if not isinstance(node, ast.Assign):
            continue

        try:

            value = ast.literal_eval(node.value)

        except (ValueError, TypeError):

            continue

        for target in node.targets:

            if (
                isinstance(target, ast.Name)
                and target.id.isupper()
            ):

                namespace[target.id] = value

    module = ast.Module(
        body=definitions,
        type_ignores=[]
    )

    ast.fix_missing_locations(module)

    exec(
        compile(module, str(path), "exec"),
        namespace
    )

    return [
        namespace[node.name]
        for node in definitions
        if isinstance(namespace[node.name], type)
        and issubclass(
            namespace[node.name],
            nn.Module
        )
    ]


neural_audit = []

for name, source in source_paths.items():

    classes = load_classes(source)

    previous_metrics = pd.read_csv(
        ROOT / "Results/v3" /
        name / "seed_metrics.csv"
    )

    previous_predictions = pd.read_csv(
        ROOT / "Results/v3" /
        name / "validation_predictions.csv.gz"
    )

    seed_predictions = []

    for seed in [42, 43, 44, 45, 46]:

        path = (
            ROOT / "Models/v3" / name /
            (name + "_seed_" + str(seed) + ".pt")
        )

        expected_hash = previous_metrics.loc[
            previous_metrics["seed"] == seed,
            "checkpoint_sha256"
        ].iloc[0]

        assert digest(path) == expected_hash

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        model = None

        for cls in classes:

            try:

                candidate = cls()

                candidate.load_state_dict(
                    checkpoint["state_dict"],
                    strict=True
                )

            except (RuntimeError, TypeError):

                continue

            model = candidate.to(device)

            break

        assert model is not None, (
            "Could not reconstruct model: " +
            name + " seed " + str(seed)
        )

        model.eval()

        # Check the reconstructed architecture on
        # saved validation predictions before testing.

        p, y_check = predict_probabilities(
            model,
            validation_loader,
            device
        )

        p = np.asarray(p).reshape(-1)

        expected = previous_predictions[
            "probability_seed_" + str(seed)
        ].to_numpy()[:sample_size]

        np.testing.assert_allclose(
            p, expected,
            atol=2e-5,
            rtol=2e-5
        )

        test_p, test_y = predict_probabilities(
            model,
            test_loader,
            device
        )

        test_p = np.asarray(
            test_p
        ).reshape(-1)

        np.testing.assert_array_equal(
            np.asarray(test_y).reshape(-1),
            targets
        )

        assert np.isfinite(test_p).all()

        assert np.all(
            (test_p >= 0) & (test_p <= 1)
        )

        seed_predictions.append(test_p)

        predictions[
            name + "_seed_" + str(seed)
        ] = test_p

        neural_audit.append({
            "model": name,
            "seed": seed,
            "checkpoint_sha256": expected_hash,
            "validation_reload_verified": True,
            "test_targets": len(test_p)
        })

        print(
            "[PASS]", name,
            "| Seed:", seed,
            "| Independent AP:",
            round(
                average_precision_score(
                    targets, test_p
                ), 5
            ),
            flush=True
        )

        del model

    predictions[name] = np.mean(
        seed_predictions,
        axis=0
    )

pd.DataFrame(neural_audit).to_csv(
    OUT / "neural_checkpoint_audit.csv",
    index=False
)

models = [
    "short_history",
    "survival",
    "gru",
    "tcn",
    "transformer",
    "proposed_v1",
    "proposed_v3"
]

print("\n===== INDEPENDENT PREDICTION COMPARISON =====")

prediction_metrics = []

subsets = [
    ("pooled", predictions)
]

subsets.extend(
    predictions.groupby("fault_family")
)

for family, group in subsets:

    y = group["target"].to_numpy()

    assert len(np.unique(y)) == 2

    for model in models:

        p = group[model].to_numpy()

        prediction_metrics.append({
            "fault_family": family,
            "model": model,
            "targets": len(y),
            "positive_rate": y.mean(),
            "average_precision":
                average_precision_score(y, p),
            "roc_auc":
                roc_auc_score(y, p),
            "brier_score":
                brier_score_loss(y, p),
            "log_loss": log_loss(
                y,
                np.clip(p, 1e-6, 1 - 1e-6)
            )
        })

prediction_table = pd.DataFrame(
    prediction_metrics
)

prediction_table.to_csv(
    OUT / "prediction_comparison.csv",
    index=False
)

print(
    prediction_table[
        prediction_table["fault_family"] == "pooled"
    ].sort_values(
        "average_precision",
        ascending=False
    ).round(6).to_string(index=False)
)

print("\n===== PRIMARY PREDICTION CLUSTER BOOTSTRAP =====")

group_codes = pd.Categorical(
    predictions["scenario_id"],
    categories=scenario_ids
).codes

assert (group_codes >= 0).all()

y = predictions["target"].to_numpy()


def prepare_ap(probabilities):

    p = np.asarray(probabilities)

    order = np.argsort(
        -p, kind="stable"
    )

    sorted_p = p[order]

    ends = np.r_[
        np.flatnonzero(
            sorted_p[:-1] != sorted_p[1:]
        ),
        len(p) - 1
    ]

    return (
        y[order],
        group_codes[order],
        ends
    )


def weighted_ap(prepared, cluster_counts):

    labels, codes, ends = prepared

    weights = cluster_counts[codes]

    positive = np.cumsum(
        weights * labels
    )[ends]

    total = np.cumsum(weights)[ends]

    if positive[-1] == 0:
        return np.nan

    precision = np.divide(
        positive,
        total,
        out=np.zeros(
            len(total), dtype=float
        ),
        where=total > 0
    )

    recall_increment = np.diff(
        np.r_[0, positive]
    ) / positive[-1]

    return float(
        np.sum(
            precision * recall_increment
        )
    )


prepared_v3 = prepare_ap(
    predictions["proposed_v3"]
)

prepared_short = prepare_ap(
    predictions["short_history"]
)

unit_weights = np.ones(56, dtype=int)

for prepared, name in [
    (prepared_v3, "proposed_v3"),
    (prepared_short, "short_history")
]:

    assert np.isclose(
        weighted_ap(prepared, unit_weights),
        average_precision_score(
            y, predictions[name]
        )
    )

observed_ap_difference = (
    weighted_ap(prepared_v3, unit_weights) -
    weighted_ap(prepared_short, unit_weights)
)

bootstrap_ap = []

for index, sample in enumerate(
    bootstrap_indices,
    1
):

    counts = np.bincount(
        sample,
        minlength=56
    )

    difference = (
        weighted_ap(prepared_v3, counts) -
        weighted_ap(prepared_short, counts)
    )

    bootstrap_ap.append(difference)

    if index % 1000 == 0:

        print(
            "Prediction bootstrap:",
            index, "/ 5000",
            flush=True
        )

bootstrap_ap = np.asarray(
    bootstrap_ap
)

bootstrap_ap = bootstrap_ap[
    np.isfinite(bootstrap_ap)
]

ap_result = {
    "proposed": "proposed_v3",
    "baseline": "short_history",
    "metric": "pooled_average_precision",
    "difference": observed_ap_difference,
    "ci_lower": float(
        np.quantile(bootstrap_ap, 0.025)
    ),
    "ci_upper": float(
        np.quantile(bootstrap_ap, 0.975)
    ),
    "bootstrap_unit": "independent_route",
    "valid_replicates": len(bootstrap_ap)
}

print(json.dumps(ap_result, indent=2))

pd.DataFrame([ap_result]).to_csv(
    OUT / "primary_prediction_bootstrap.csv",
    index=False
)

print("\n===== ROUTE-LEVEL PREDICTION TESTS =====")

route_ap_rows = []

for route, group in predictions.groupby(
    "scenario_id"
):

    if group["target"].nunique() != 2:
        continue

    values = {
        "scenario_id": route
    }

    for model in models:

        values[model] = average_precision_score(
            group["target"],
            group[model]
        )

    route_ap_rows.append(values)

route_ap = pd.DataFrame(
    route_ap_rows
).set_index(
    "scenario_id"
).reindex(
    scenario_ids
)

route_ap.to_csv(
    OUT / "route_prediction_ap.csv"
)

prediction_tests = []

if not route_ap.isna().any().any():

    for model in [
        "short_history",
        "survival",
        "gru",
        "tcn",
        "transformer"
    ]:

        result = paired_stats(
            (
                route_ap["proposed_v3"] -
                route_ap[model]
            ).to_numpy()
        )

        prediction_tests.append({
            "proposed": "proposed_v3",
            "baseline": model,
            "metric": "macro_route_average_precision",
            **result
        })

if prediction_tests:

    table = pd.DataFrame(
        prediction_tests
    )

    table["holm_adjusted_p"] = holm(
        table["permutation_p"]
    )

    table.to_csv(
        OUT / "route_prediction_statistics.csv",
        index=False
    )

print("\n===== FINAL EVIDENCE EXPORT =====")

predictions.to_csv(
    OUT / "matched_prediction_scores.csv.gz",
    index=False,
    compression="gzip"
)

failure_rows = []

for path in sorted(
    (LIVE / "_incomplete").glob("*/failure.json")
):

    failure_rows.append(
        json.loads(
            path.read_text()
        )
    )

pd.DataFrame(failure_rows).to_csv(
    OUT / "technical_failure_attempts.csv",
    index=False
)

for path, expected in frozen["protected_hashes"].items():

    assert digest(ROOT / path) == expected, path

for path, expected in live_artifacts.items():

    assert digest(ROOT / path) == expected, path

print("[PASS] Original experimental artifacts unchanged")

final = {
    "completed_implementation_step": 62,
    "independent_route_scenarios": 56,
    "completed_live_trials": 168,
    "total_control_steps": 100800,
    "technical_failure_attempts":
        len(failure_rows),
    "verified_neural_checkpoints":
        len(neural_audit),
    "matched_prediction_targets":
        len(predictions),
    "positive_prediction_targets":
        int(predictions["target"].sum()),
    "compared_prediction_models": len(models),
    "bootstrap_replicates": REPLICATES,
    "paired_permutation_replicates": 10000,
    "multiple_comparison_correction": "Holm",
    "primary_vehicle_metric":
        "paired_route_progress",
    "primary_prediction_metric":
        "pooled_average_precision",
    "prediction_reference_policy":
        BASELINE,
    "prediction_ground_truth":
        "future injected telemetry dropout onsets",
    "prediction_recovery_eligibility":
        "previous injected fault and five healthy frames",
    "model_retraining": False,
    "test_based_model_selection": False,
    "real_world_safety_certified": False,
    "frozen_artifacts_unchanged": True,
    "all_implementation_checks_passed": True,
    "execution_seconds":
        time.perf_counter() - started
}

(OUT / "verification.json").write_text(
    json.dumps(final, indent=4)
)

print(json.dumps(final, indent=4))

print("=" * 65)
print("STEP 62 STATISTICAL ANALYSIS COMPLETED")
print("=" * 65)
