import sys
import json
import hashlib
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.special import expit

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)

ROOT = Path.cwd()

for folder in [
    "Scripts", "Scripts/v3", "Scripts/v4"
]:
    sys.path.insert(0, str(ROOT / folder))

from recurrence_hazard_features import (
    encode_features, feature_names
)

from risk_calibration import apply_calibration

OUT = ROOT / "Results/v5/prediction_generalization"

MODELS = ROOT / "Models/v5/candidates"

OUT.mkdir(parents=True, exist_ok=True)

MODELS.mkdir(parents=True, exist_ok=True)

HOLDOUT = [
    "holdout_weibull",
    "holdout_cross_sensor_cascade"
]


def digest(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


print("=" * 65)
print("V5 RECOVERY-CONDITIONED PREDICTION")
print("=" * 65)

start = time.perf_counter()

protected = json.loads(
    (
        ROOT /
        "Results/v5/recovery_validation/source_hashes.json"
    ).read_text()
)

for path, expected in protected.items():
    assert digest(ROOT / path) == expected, path

print("[PASS] Previous artifacts preserved")

reference_path = (
    ROOT / "Models/v4/selected_predictor.joblib"
)

reference_calibration_path = (
    ROOT / "Models/v4/calibration.json"
)

reference = joblib.load(reference_path)

assert reference["variant"] == "target_cross"

reference_calibration = json.loads(
    reference_calibration_path.read_text()
)

names = feature_names("target_cross")

assert len(names) == 69

assert reference["feature_names"] == names

full_indices = list(range(len(names)))

reduced_indices = [
    i for i, name in enumerate(names)
    if not (
        name.endswith("_channel_1")
        or name.endswith("_channel_2")
    )
]

common_parameters = {
    "learning_rate": 0.08,
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 80,
    "l2_regularization": 2.0,
    "early_stopping": False,
    "random_state": 42
}

candidates = {
    "v5_balanced_cross": {
        "indices": full_indices,
        "parameters": common_parameters
    },

    "v5_reduced_quality": {
        "indices": reduced_indices,
        "parameters": common_parameters
    },

    "v5_regularized_cross": {
        "indices": full_indices,
        "parameters": {
            **common_parameters,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 150,
            "l2_regularization": 8.0
        }
    }
}

protocol = {
    "training_scope": "existing_training_parents_only",
    "selection_scope": "existing_validation_parents_only",
    "prediction_target": "original_recurrence_target",
    "forecast_horizon_frames": 20,
    "candidate_configurations": candidates,
    "heldout_development_families": HOLDOUT,
    "calibration_folds": 4,
    "calibration_scope":
        "Observable recovery-eligible validation targets",
    "selection_requirements": [
        "Pooled raw AP not below V4",
        "Worst domain AP skill not below V4",
        "Heldout family AP skill not below V4",
        "Recovery-conditioned cross-fitted Brier not above V4",
        "At least one predictive or calibration improvement"
    ],
    "independent_test_used": False
}

protocol_path = OUT / "training_protocol.json"

if protocol_path.exists():

    assert json.loads(
        protocol_path.read_text()
    ) == protocol

else:

    protocol_path.write_text(
        json.dumps(protocol, indent=4)
    )

print("\n===== DEVELOPMENT DATA PREPARATION =====")

sources = {
    "original":
        "Datasets/processed/research_dataset/dataset_manifest.csv",

    "augmented":
        "Datasets/processed/v2_augmentation/augmentation_manifest.csv",

    "diverse":
        "Datasets/processed/v4/diverse_faults/dataset_manifest.csv"
}

tables = []

for domain, relative in sources.items():

    path = ROOT / relative

    protected[relative] = digest(path)

    table = pd.read_csv(path)

    table = table[
        table.split.isin(["train", "validation"])
    ].copy()

    table["dataset"] = domain

    tables.append(table)

manifest = pd.concat(
    tables, ignore_index=True
)

assert manifest.episode_id.is_unique

train_parents = set(
    manifest.loc[
        manifest.split == "train",
        "parent_episode_id"
    ]
)

validation_parents = set(
    manifest.loc[
        manifest.split == "validation",
        "parent_episode_id"
    ]
)

assert len(train_parents) == 12
assert len(validation_parents) == 8

assert train_parents.isdisjoint(validation_parents)

assert not (
    manifest.split.eq("train")
    & manifest.scenario.isin(HOLDOUT)
).any()

print("[PASS] Train and validation parent separation")
print("[PASS] Original held-out test observations excluded")


def prepare(split):

    feature_blocks = []
    metadata = []

    entries = manifest[
        manifest.split == split
    ]

    for number, entry in enumerate(
        entries.to_dict("records"), 1
    ):

        observation_path = (
            ROOT / entry["observation_path"]
        )

        label_path = ROOT / entry["label_path"]

        for path in [observation_path, label_path]:

            relative = str(path.relative_to(ROOT))

            actual = digest(path)

            if relative in protected:

                assert protected[relative] == actual

            protected[relative] = actual

        if entry["dataset"] == "diverse":

            assert digest(observation_path) == (
                entry["observation_sha256"]
            )

            assert digest(label_path) == (
                entry["label_sha256"]
            )

        with np.load(
            observation_path, allow_pickle=False
        ) as file:

            x = file["x"]

        with np.load(
            label_path, allow_pickle=False
        ) as file:

            target = file["recurrence_target"]

        t, sensor = np.where(target >= 0)

        if not len(t):
            continue

        y = target[t, sensor].astype(np.int8)

        assert np.isin(y, [0, 1]).all()

        features = encode_features(
            x, t, sensor, "target_cross"
        )

        feature_blocks.append(features)

        recovery = (
            (features[:, names.index("observed_fault")] == 0)
            & (
                features[:, names.index("has_fault_history")]
                == 1
            )
            & (
                features[:, names.index("healthy_age_log")]
                >= np.log1p(5) - 1e-6
            )
        )

        metadata.append(pd.DataFrame({
            "episode_id": entry["episode_id"],
            "parent_episode_id": entry["parent_episode_id"],
            "dataset": entry["dataset"],
            "scenario": entry["scenario"],
            "frame": t,
            "sensor_index": sensor,
            "target": y,
            "recovery_eligible": recovery
        }))

        if number % 20 == 0 or number == len(entries):

            print(
                split, ":", number, "/", len(entries),
                flush=True
            )

    X = np.concatenate(feature_blocks)

    meta = pd.concat(metadata, ignore_index=True)

    assert len(X) == len(meta)

    assert np.isfinite(X).all()

    assert not meta.duplicated([
        "episode_id", "frame", "sensor_index"
    ]).any()

    return X, meta


X, train = prepare("train")

V, val = prepare("validation")

y = train.target.to_numpy()
vy = val.target.to_numpy()

eligible = val.recovery_eligible.to_numpy(dtype=bool)

assert eligible.any()

print("Training targets:", len(train))
print("Validation targets:", len(val))
print("Recovery-conditioned targets:", int(eligible.sum()))

print("\n===== RECOVERY-CONDITIONED TRAINING WEIGHTS =====")

train["emphasis"] = np.where(
    train.recovery_eligible, 2.0, 1.0
)

families = train.groupby(
    "dataset"
).scenario.transform("nunique")

parents = train.groupby([
    "dataset", "scenario"
]).parent_episode_id.transform("nunique")

sensor_count = train.groupby([
    "dataset", "scenario", "parent_episode_id"
]).sensor_index.transform("nunique")

group_weight = train.groupby([
    "dataset",
    "scenario",
    "parent_episode_id",
    "sensor_index"
]).emphasis.transform("sum")

weights = (
    train.emphasis.to_numpy()
    / (
        families.to_numpy()
        * parents.to_numpy()
        * sensor_count.to_numpy()
        * group_weight.to_numpy()
    )
)

weights *= len(weights) / weights.sum()

assert np.isfinite(weights).all()

assert (weights > 0).all()

train["weight"] = weights

train.groupby([
    "dataset", "scenario", "sensor_index"
]).weight.agg([
    "size", "sum"
]).to_csv(
    OUT / "training_weight_distribution.csv"
)

print("[PASS] Domain, parent and sensor balancing verified")


print("\n===== FROZEN V4 REFERENCE =====")

probabilities = {
    "frozen_v4": reference["model"].predict_proba(V)[:, 1]
}

frozen_calibrated = apply_calibration(
    probabilities["frozen_v4"],
    reference_calibration
)

print(
    "V4 validation AP:",
    average_precision_score(
        vy, probabilities["frozen_v4"]
    )
)


print("\n===== TRAINING V5 CANDIDATES =====")

paths = {}

for name, configuration in candidates.items():

    indices = configuration["indices"]

    parameters = configuration["parameters"]

    training_started = time.perf_counter()

    model = HistGradientBoostingClassifier(
        **parameters
    )

    model.fit(
        X[:, indices],
        y,
        sample_weight=weights
    )

    p = model.predict_proba(
        V[:, indices]
    )[:, 1]

    probabilities[name] = p

    path = MODELS / (name + ".joblib")

    joblib.dump({
        "model": model,
        "variant": "target_cross",
        "feature_names": [
            names[i] for i in indices
        ],
        "feature_indices": indices,
        "parameters": parameters,
        "forecast_horizon_frames": 20,
        "training_scope": "development_only"
    }, path)

    loaded = joblib.load(path)

    assert np.allclose(
        loaded["model"].predict_proba(
            V[:200, indices]
        )[:, 1],
        p[:200]
    )

    paths[name] = path

    print(
        "[PASS]", name,
        "| AP:", round(average_precision_score(vy, p), 6),
        "| Seconds:",
        round(time.perf_counter() - training_started, 2),
        flush=True
    )

print("\n===== GROUPED SENSOR-SPECIFIC CALIBRATION =====")

sensor = val.sensor_index.to_numpy()

groups = val.parent_episode_id.to_numpy()


def logits(p):

    p = np.clip(p, 1e-6, 1 - 1e-6)

    return np.log(p / (1 - p))


def fit_calibrator(p, target):

    if np.unique(target).size < 2:

        return {"method": "identity"}

    model = LogisticRegression(
        C=1.0,
        max_iter=200
    )

    model.fit(
        logits(p).reshape(-1, 1),
        target
    )

    coefficient = float(model.coef_[0, 0])

    if coefficient <= 0:

        return {"method": "identity"}

    return {
        "method": "platt",
        "coefficient": coefficient,
        "intercept": float(model.intercept_[0])
    }


def calibrate(p, config):

    if config["method"] == "identity":

        return p.copy()

    return expit(
        config["coefficient"] * logits(p)
        + config["intercept"]
    )


def crossfit(p):

    oof = np.full(len(p), np.nan)

    splitter = GroupKFold(n_splits=4)

    for fit, held in splitter.split(
        p, vy, groups
    ):

        assert set(groups[fit]).isdisjoint(
            groups[held]
        )

        for s in range(3):

            fit_mask = fit[
                (sensor[fit] == s)
                & eligible[fit]
            ]

            held_mask = held[
                sensor[held] == s
            ]

            config = fit_calibrator(
                p[fit_mask],
                vy[fit_mask]
            )

            oof[held_mask] = calibrate(
                p[held_mask], config
            )

    assert np.isfinite(oof).all()

    final = {}

    for s in range(3):

        mask = eligible & (sensor == s)

        final[str(s)] = fit_calibrator(
            p[mask], vy[mask]
        )

    return oof, final


domain = (
    val.dataset + "|" + val.scenario
).to_numpy()

holdout = val.scenario.isin(HOLDOUT).to_numpy()

assert holdout.any()

comparison = []
domain_rows = []
sensor_rows = []

calibrators = {}

frozen_brier = brier_score_loss(
    vy[eligible],
    frozen_calibrated[eligible]
)

for name, p in probabilities.items():

    oof, configurations = crossfit(p)

    calibrators[name] = configurations

    val[name + "_raw"] = p

    val[name + "_sensor_oof"] = oof

    skills = []
    holdout_skills = []

    for group in sorted(set(domain)):

        mask = domain == group

        if np.unique(vy[mask]).size < 2:
            continue

        prevalence = vy[mask].mean()

        ap = average_precision_score(
            vy[mask], p[mask]
        )

        skill = (
            ap - prevalence
        ) / (1 - prevalence)

        skills.append(skill)

        if holdout[mask].all():

            holdout_skills.append(skill)

        domain_rows.append({
            "model": name,
            "domain": group,
            "targets": int(mask.sum()),
            "prevalence": prevalence,
            "average_precision": ap,
            "ap_skill": skill
        })

    assert len(holdout_skills) == 2

    for s, sensor_name in enumerate([
        "camera", "lidar", "radar"
    ]):

        mask = eligible & (sensor == s)

        if mask.any():

            sensor_rows.append({
                "model": name,
                "sensor": sensor_name,
                "targets": int(mask.sum()),
                "raw_brier":
                    brier_score_loss(vy[mask], p[mask]),
                "sensor_calibrated_brier":
                    brier_score_loss(vy[mask], oof[mask])
            })

    comparison.append({
        "model": name,
        "average_precision":
            average_precision_score(vy, p),
        "roc_auc":
            roc_auc_score(vy, p),
        "mean_domain_skill":
            float(np.mean(skills)),
        "worst_domain_skill":
            float(np.min(skills)),
        "holdout_skill":
            float(np.mean(holdout_skills)),
        "holdout_ap":
            average_precision_score(
                vy[holdout], p[holdout]
            ),
        "recovery_raw_brier":
            brier_score_loss(
                vy[eligible], p[eligible]
            ),
        "recovery_calibrated_brier":
            brier_score_loss(
                vy[eligible], oof[eligible]
            )
    })

table = pd.DataFrame(comparison).set_index("model")

base = table.loc["frozen_v4"]

brier_limit = min(
    frozen_brier,
    base.recovery_calibrated_brier
)

table["robust_score"] = (
    0.5 * table.mean_domain_skill
    + 0.3 * table.worst_domain_skill
    + 0.2 * table.holdout_skill
)

strict_improvement = (
    (table.average_precision > base.average_precision)
    | (table.worst_domain_skill > base.worst_domain_skill)
    | (table.holdout_skill > base.holdout_skill)
    | (table.recovery_calibrated_brier < brier_limit)
)

table["feasible"] = (
    (table.index != "frozen_v4")
    & (table.average_precision >= base.average_precision)
    & (table.worst_domain_skill >= base.worst_domain_skill)
    & (table.holdout_skill >= base.holdout_skill)
    & (table.recovery_calibrated_brier <= brier_limit)
    & strict_improvement
)

table = table.sort_values(
    ["robust_score", "average_precision"],
    ascending=False
)

print("\n===== MODEL PERFORMANCE =====")

print(table.round(6).to_string())

table.to_csv(
    OUT / "candidate_comparison.csv"
)

pd.DataFrame(domain_rows).to_csv(
    OUT / "domain_metrics.csv",
    index=False
)

pd.DataFrame(sensor_rows).to_csv(
    OUT / "sensor_calibration_metrics.csv",
    index=False
)

val["frozen_v4_deployment_calibration"] = (
    frozen_calibrated
)

val.to_csv(
    OUT / "validation_predictions.csv.gz",
    index=False,
    compression="gzip"
)

feasible = table[table.feasible]

selected = (
    str(feasible.index[0])
    if len(feasible)
    else "frozen_v4"
)

chosen_path = (
    paths[selected]
    if len(feasible)
    else reference_path
)

record = {
    "candidate": selected,
    "checkpoint_path":
        str(chosen_path.relative_to(ROOT)),
    "checkpoint_sha256": digest(chosen_path),
    "development_gate_passed": bool(len(feasible)),
    "candidate_only": True,
    "sensor_calibrators":
        calibrators[selected] if len(feasible) else None,
    "calibration_use":
        "Recovery-conditioned experimental calibration",
    "recovery_policy_validation_required": True,
    "independent_test_required": True,
    "deployment_approved": False
}

(OUT / "selected_candidate.json").write_text(
    json.dumps(record, indent=4)
)

(OUT / "sensor_calibration_candidates.json").write_text(
    json.dumps(calibrators, indent=4)
)

print("\n===== FINAL INTEGRITY VERIFICATION =====")

for path, expected in protected.items():

    assert digest(ROOT / path) == expected, path

(OUT / "source_hashes.json").write_text(
    json.dumps(protected, indent=4)
)

chosen = table.loc[selected]

report = {
    "completed_implementation_step": "88A",
    "training_parent_episodes": len(train_parents),
    "validation_parent_episodes": len(validation_parents),
    "training_targets": len(train),
    "validation_targets": len(val),
    "recovery_conditioned_targets": int(eligible.sum()),
    "trained_candidates": len(candidates),
    "feasible_candidates": len(feasible),
    "selected_candidate": selected,
    "development_gate_passed": bool(len(feasible)),
    "v4_average_precision":
        float(base.average_precision),
    "selected_average_precision":
        float(chosen.average_precision),
    "v4_holdout_ap": float(base.holdout_ap),
    "selected_holdout_ap": float(chosen.holdout_ap),
    "v4_worst_domain_skill":
        float(base.worst_domain_skill),
    "selected_worst_domain_skill":
        float(chosen.worst_domain_skill),
    "v4_frozen_recovery_brier": float(frozen_brier),
    "v4_cross_fitted_recovery_brier":
        float(base.recovery_calibrated_brier),
    "selected_cross_fitted_recovery_brier":
        float(chosen.recovery_calibrated_brier),
    "independent_test_loaded": False,
    "previous_artifacts_unchanged": True,
    "recovery_availability_verified": False,
    "real_world_safety_certified": False,
    "execution_seconds":
        round(time.perf_counter() - start, 2),
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

if len(feasible):

    print("[PASS] V5 predictive development gate satisfied")

else:

    print(
        "[INFO] No candidate meets every predictive "
        "constraint. Original V4 retained."
    )

print("=" * 65)
print("STEP 88A COMPLETED SUCCESSFULLY")
print("=" * 65)
