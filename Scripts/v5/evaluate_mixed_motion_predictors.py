import sys
import json
import hashlib
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.special import expit

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)

ROOT = Path.cwd()

for folder in ["Scripts", "Scripts/v3", "Scripts/v4"]:

    sys.path.insert(0, str(ROOT / folder))

from recurrence_hazard_features import (
    encode_features,
    feature_names
)

OUT = ROOT / "Results/v5/mixed_motion_evaluation"

CALIBRATION = ROOT / "Models/v5/mixed_motion_calibration"

TRAINING = ROOT / "Results/v5/mixed_motion_training"

VARIANT = "target_cross"

SENSORS = ["camera", "lidar", "radar"]

HOLDOUT = [
    "holdout_weibull",
    "holdout_cross_sensor_cascade"
]

MODELS = {
    "frozen_v4":
        ROOT / "Models/v4/selected_predictor.joblib",

    "v5_mixed_only":
        ROOT / "Models/v5/mixed_motion/v5_mixed_only.joblib",

    "v5_combined":
        ROOT / "Models/v5/mixed_motion/v5_combined.joblib"
}

SOURCES = {
    "original":
        ROOT / "Datasets/processed/research_dataset/dataset_manifest.csv",

    "v2_augmented":
        ROOT / "Datasets/processed/v2_augmentation/augmentation_manifest.csv",

    "v4_diverse":
        ROOT / "Datasets/processed/v4/diverse_faults/dataset_manifest.csv",

    "v5_mixed_motion":
        ROOT / "Datasets/processed/v5/mixed_motion_faults/dataset_manifest.csv"
}

def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def load(path):

    return json.loads(path.read_text())


def save(path, payload):

    path.write_text(
        json.dumps(payload, indent=4, allow_nan=False)
    )


def verify(inventory):

    for path, expected in inventory.items():

        assert sha(ROOT / path) == expected, path


started = time.perf_counter()

OUT.mkdir(parents=True, exist_ok=True)

CALIBRATION.mkdir(parents=True, exist_ok=True)

assert not (
    OUT / "verification.json"
).exists(), "Evaluation already completed"

print("===== PREVIOUS RESEARCH VERIFICATION =====")

protected = load(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen = load(
    ROOT / "Results/v4/independent_protocol/frozen_artifacts.json"
)

training_sources = load(
    TRAINING / "source_hashes.json"
)

mixed_sources = load(
    ROOT / "Results/v5/mixed_motion_dataset/source_hashes.json"
)

verify(protected)
verify(frozen)
verify(training_sources)
verify(mixed_sources)

training = load(TRAINING / "verification.json")

assert training["all_implementation_checks_passed"]

assert not training[
    "validation_observation_arrays_loaded"
]

model_hashes = {
    str(path.relative_to(ROOT)): sha(path)
    for path in MODELS.values()
}

audit = pd.read_csv(
    TRAINING / "candidate_training_summary.csv"
)

for row in audit.to_dict("records"):

    assert sha(
        ROOT / row["checkpoint_path"]
    ) == row["checkpoint_sha256"]

print("[PASS] Original and new model checkpoints verified")

print("===== FREEZING EVALUATION CRITERIA =====")

protocol = {
    "step": "88E",
    "baseline": "frozen_v4",
    "minimum_mixed_ap_gain": 0.005,
    "historical_ap_must_not_decrease": True,
    "worst_domain_ap_skill_must_not_decrease": True,
    "holdout_ap_skill_must_not_decrease": True,
    "recovery_brier_must_not_increase": True,
    "brier_reference": (
        "Lower of frozen V4 deployment calibration "
        "and grouped out-of-fold V4 calibration"
    ),
    "ap_skill_definition": "(AP - prevalence)/(1 - prevalence)",
    "calibration_folds": 4,
    "calibration_group": "parent_episode_id",
    "calibration_type": "sensor_specific_platt",
    "recovery_condition": (
        "observable healthy, previous observed fault, "
        "minimum 5 healthy frames"
    ),
    "independent_test_used": False,
    "selection_scope": "development_validation_only"
}

save(
    OUT / "evaluation_protocol.json",
    protocol
)

print("===== LOADING MATCHED VALIDATION TARGETS =====")

names = list(feature_names(VARIANT))

models = {}

for name, path in MODELS.items():

    checkpoint = joblib.load(path)

    assert checkpoint["variant"] == VARIANT

    assert list(checkpoint["feature_names"]) == names

    models[name] = checkpoint["model"]

scaler_path = (
    ROOT /
    "Datasets/processed/research_dataset/training_scaler.json"
)

scaler = load(scaler_path)

v4_calibration_path = ROOT / "Models/v4/calibration.json"

v4_calibration = load(v4_calibration_path)

def apply_platt(p, config):

    p = np.asarray(p, dtype=float)

    if config["method"] == "identity":

        return p.copy()

    assert config["method"] == "platt"

    p = np.clip(p, 1e-6, 1 - 1e-6)

    return expit(
        config["coefficient"] * np.log(p / (1 - p))
        + config["intercept"]
    )


records = []

snapshot = model_hashes.copy()

for path in [
    scaler_path,
    v4_calibration_path,
    ROOT / "Scripts/v4/recurrence_hazard_features.py"
] + list(SOURCES.values()):

    snapshot[
        str(path.relative_to(ROOT))
    ] = sha(path)

training_parents = set()

validation_parents = set()

for dataset, path in SOURCES.items():

    table = pd.read_csv(path)

    training_parents.update(
        table.loc[
            table["split"] == "train",
            "parent_episode_id"
        ].astype(str)
    )

    entries = table[
        table["split"] == "validation"
    ]

    validation_parents.update(
        entries["parent_episode_id"].astype(str)
    )

    domain = (
        "mixed_motion"
        if dataset == "v5_mixed_motion"
        else "historical"
    )

    for number, entry in enumerate(
        entries.to_dict("records"), start=1
    ):

        op = ROOT / entry["observation_path"]

        lp = ROOT / entry["label_path"]

        if dataset in [
            "v4_diverse",
            "v5_mixed_motion"
        ]:

            assert sha(op) == entry["observation_sha256"]

            assert sha(lp) == entry["label_sha256"]

        for file in [op, lp]:

            snapshot[
                str(file.relative_to(ROOT))
            ] = sha(file)

        with np.load(op, allow_pickle=False) as file:

            x = file["x"]

        with np.load(lp, allow_pickle=False) as file:

            target = file["recurrence_target"]

        t, s = np.where(target >= 0)

        if not len(t):

            continue

        features = encode_features(
            x, t, s, VARIANT
        ).astype(np.float32)

        assert np.isfinite(features).all()

        recovery = (
            (features[:, names.index("observed_fault")] < 0.5)
            & (features[:, names.index("has_fault_history")] >= 0.5)
            & (
                features[:, names.index("healthy_age_log")]
                >= np.log1p(5) - 1e-6
            )
        )

        if domain == "mixed_motion":

            raw_path = (
                ROOT /
                "Datasets/raw/v5/mixed_motion_development" /
                str(entry["parent_episode_id"]) /
                "sensor_telemetry.csv"
            )

            speed = pd.read_csv(
                raw_path,
                usecols=["speed_kmh"]
            )["speed_kmh"].to_numpy()[t]

            motion = np.where(
                speed <= 0.5,
                "stationary",
                np.where(
                    speed >= 5,
                    "moving",
                    "intermediate"
                )
            )

        else:

            motion = np.full(
                len(t), "historical"
            )

        frame = pd.DataFrame({
            "episode_id": entry["episode_id"],
            "parent_episode_id": entry["parent_episode_id"],
            "dataset": dataset,
            "domain": domain,
            "scenario": entry["scenario"],
            "frame": t,
            "sensor_index": s,
            "target": target[t, s],
            "recovery_eligible": recovery,
            "motion": motion
        })

        for name, model in models.items():

            frame[name] = model.predict_proba(
                features
            )[:, 1]

        records.append(frame)

        if number % 20 == 0:

            print(
                dataset,
                "| Episodes:",
                number, "/", len(entries),
                flush=True
            )

data = pd.concat(
    records, ignore_index=True
)

del records

assert len(data) == 359569

assert len(validation_parents) == 16

assert training_parents.isdisjoint(
    validation_parents
)

assert not data.duplicated([
    "episode_id", "frame", "sensor_index"
]).any()

counts = data.groupby("domain").size()

assert counts["historical"] == 212171

assert counts["mixed_motion"] == 147398

save(
    OUT / "source_hashes.json",
    snapshot
)

print("[PASS] All 359,569 matched validation targets")

print("[PASS] Parent separation verified")

print("===== GROUPED CALIBRATION FOLDS =====")

parent_folds = {}

for domain in [
    "historical",
    "mixed_motion"
]:

    parents = sorted(
        data.loc[
            data["domain"] == domain,
            "parent_episode_id"
        ].unique()
    )

    assert len(parents) == 8

    for i, parent in enumerate(parents):

        parent_folds[parent] = i % 4

data["fold"] = data[
    "parent_episode_id"
].map(parent_folds)

assert data["fold"].notna().all()

save(
    OUT / "parent_folds.json",
    parent_folds
)

def fit_platt(table, name):

    p = np.clip(
        table[name].to_numpy(),
        1e-6,
        1 - 1e-6
    )

    y = table["target"].to_numpy()

    assert len(np.unique(y)) == 2

    count = table.groupby([
        "domain", "parent_episode_id"
    ])["target"].transform("size")

    parents = table.groupby(
        "domain"
    )["parent_episode_id"].transform("nunique")

    w = 1.0 / (
        count.to_numpy() * parents.to_numpy()
    )

    w *= len(w) / w.sum()

    model = LogisticRegression(
        C=1.0,
        max_iter=300
    )

    model.fit(
        np.log(p / (1 - p)).reshape(-1, 1),
        y,
        sample_weight=w
    )

    return {
        "method": "platt",
        "coefficient": float(model.coef_[0, 0]),
        "intercept": float(model.intercept_[0])
    }


eligible = data["recovery_eligible"]

data["v4_deployment_calibrated"] = apply_platt(
    data["frozen_v4"],
    v4_calibration
)

calibrators = {}

for name in MODELS:

    print("Calibrating:", name, flush=True)

    column = name + "_oof"

    data[column] = np.nan

    fold_configuration = {}

    for fold in range(4):

        fold_configuration[str(fold)] = {}

        for index, sensor in enumerate(SENSORS):

            fit_mask = (
                eligible
                & (data["fold"] != fold)
                & (data["sensor_index"] == index)
            )

            predict_mask = (
                (data["fold"] == fold)
                & (data["sensor_index"] == index)
            )

            assert set(
                data.loc[fit_mask, "parent_episode_id"]
            ).isdisjoint(
                data.loc[
                    predict_mask, "parent_episode_id"
                ]
            )

            configuration = fit_platt(
                data.loc[fit_mask], name
            )

            fold_configuration[
                str(fold)
            ][sensor] = configuration

            data.loc[predict_mask, column] = (
                apply_platt(
                    data.loc[predict_mask, name],
                    configuration
                )
            )

    assert np.isfinite(
        data[column].to_numpy()
    ).all()

    final_configuration = {}

    for index, sensor in enumerate(SENSORS):

        final_configuration[sensor] = fit_platt(
            data.loc[
                eligible
                & (data["sensor_index"] == index)
            ],
            name
        )

    configuration = {
        "model": name,
        "method": "sensor_specific_platt",
        "sensors": final_configuration,
        "folds": fold_configuration,
        "scope": "development_validation",
        "model_sha256": sha(MODELS[name])
    }

    save(
        CALIBRATION / (name + ".json"),
        configuration
    )

    calibrators[name] = configuration

print("[PASS] Grouped out-of-fold calibration verified")

def metrics(table, name):

    y = table["target"].to_numpy()

    p = table[name].to_numpy()

    prior = float(y.mean())

    if len(np.unique(y)) != 2:

        return None

    ap = float(average_precision_score(y, p))

    return {
        "targets": len(y),
        "positive_rate": prior,
        "average_precision": ap,
        "ap_skill": (ap - prior) / (1 - prior),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p))
    }


print("===== GENERALIZATION METRICS =====")

comparisons = []

groups = {
    "all": data
}

for domain, group in data.groupby("domain"):

    groups[domain] = group

    holdout = group[
        group["scenario"].isin(HOLDOUT)
    ]

    groups[domain + "_holdout"] = holdout

domain_groups = []

for keys, group in data.groupby([
    "dataset", "scenario"
]):

    label = "/".join(keys)

    if group["target"].nunique() == 2:

        groups[label] = group

        domain_groups.append(label)

for motion, group in data[
    data["domain"] == "mixed_motion"
].groupby("motion"):

    groups["motion_" + motion] = group

for group_name, group in groups.items():

    for name in MODELS:

        result = metrics(group, name)

        if result is not None:

            comparisons.append({
                "group": group_name,
                "model": name,
                **result
            })

comparison = pd.DataFrame(comparisons)

comparison.to_csv(
    OUT / "prediction_comparison.csv",
    index=False
)

print(
    comparison[
        comparison["group"].isin([
            "all",
            "historical",
            "mixed_motion",
            "historical_holdout",
            "mixed_motion_holdout",
            "motion_stationary",
            "motion_moving"
        ])
    ].round(5).to_string(index=False)
)

print("===== RECOVERY CALIBRATION COMPARISON =====")

calibration_rows = []

for domain in [
    "historical", "mixed_motion"
]:

    subset = data.loc[
        eligible & (data["domain"] == domain)
    ]

    assert subset["target"].nunique() == 2

    for column in [
        "v4_deployment_calibrated",
        "frozen_v4_oof",
        "v5_mixed_only_oof",
        "v5_combined_oof"
    ]:

        calibration_rows.append({
            "domain": domain,
            "model": column,
            "targets": len(subset),
            "brier_score": float(
                brier_score_loss(
                    subset["target"],
                    subset[column]
                )
            )
        })

calibration_table = pd.DataFrame(calibration_rows)

calibration_table.to_csv(
    OUT / "recovery_calibration_comparison.csv",
    index=False
)

print(
    calibration_table.round(6).to_string(index=False)
)

print("===== DEVELOPMENT IMPROVEMENT GATES =====")

def score(name, group, metric):

    row = comparison[
        (comparison["model"] == name)
        & (comparison["group"] == group)
    ]

    assert len(row) == 1

    return float(row.iloc[0][metric])


def brier(domain, name):

    row = calibration_table[
        (calibration_table["domain"] == domain)
        & (calibration_table["model"] == name)
    ]

    assert len(row) == 1

    return float(row.iloc[0]["brier_score"])


def worst_skill(name):

    subset = comparison[
        (comparison["model"] == name)
        & comparison["group"].isin(domain_groups)
    ]

    assert len(subset) == len(domain_groups)

    return float(subset["ap_skill"].min())


reference = "frozen_v4"

gates = []

for name in [
    "v5_mixed_only",
    "v5_combined"
]:

    historical_gain = (
        score(name, "historical", "average_precision")
        - score(reference, "historical", "average_precision")
    )

    mixed_gain = (
        score(name, "mixed_motion", "average_precision")
        - score(reference, "mixed_motion", "average_precision")
    )

    historical_holdout_gain = (
        score(name, "historical_holdout", "ap_skill")
        - score(reference, "historical_holdout", "ap_skill")
    )

    mixed_holdout_gain = (
        score(name, "mixed_motion_holdout", "ap_skill")
        - score(reference, "mixed_motion_holdout", "ap_skill")
    )

    worst_gain = (
        worst_skill(name) - worst_skill(reference)
    )

    brier_difference = {}

    for domain in [
        "historical", "mixed_motion"
    ]:

        baseline_brier = min(
            brier(domain, "v4_deployment_calibrated"),
            brier(domain, "frozen_v4_oof")
        )

        brier_difference[domain] = (
            brier(domain, name + "_oof")
            - baseline_brier
        )

    checks = {
        "historical_ap": historical_gain >= -1e-10,
        "mixed_ap": mixed_gain >= 0.005,
        "historical_holdout": historical_holdout_gain >= -1e-10,
        "mixed_holdout": mixed_holdout_gain >= -1e-10,
        "worst_domain": worst_gain >= -1e-10,
        "historical_calibration":
            brier_difference["historical"] <= 1e-10,
        "mixed_calibration":
            brier_difference["mixed_motion"] <= 1e-10
    }

    gates.append({
        "candidate": name,
        "historical_ap_gain": historical_gain,
        "mixed_ap_gain": mixed_gain,
        "historical_holdout_skill_gain":
            historical_holdout_gain,
        "mixed_holdout_skill_gain":
            mixed_holdout_gain,
        "worst_domain_skill_gain": worst_gain,
        "historical_brier_difference":
            brier_difference["historical"],
        "mixed_brier_difference":
            brier_difference["mixed_motion"],
        **checks,
        "feasible": all(checks.values())
    })

gate_table = pd.DataFrame(gates)

gate_table.to_csv(
    OUT / "candidate_selection_gates.csv",
    index=False
)

print(
    gate_table.round(6).to_string(index=False)
)

feasible = gate_table[
    gate_table["feasible"]
].sort_values(
    ["mixed_ap_gain", "historical_ap_gain"],
    ascending=False
)

selected = (
    feasible.iloc[0]["candidate"]
    if len(feasible)
    else reference
)

selection = {
    "selected_candidate": selected,
    "development_gate_passed": bool(len(feasible)),
    "candidate_checkpoint": str(
        MODELS[selected].relative_to(ROOT)
    ),
    "candidate_sha256": sha(MODELS[selected]),
    "calibration_path": (
        str(
            (
                CALIBRATION / (selected + ".json")
            ).relative_to(ROOT)
        )
        if selected != reference
        else "Models/v4/calibration.json"
    ),
    "independent_test_used": False,
    "recovery_optimization_required": True,
    "deployment_approved": False
}

save(
    OUT / "selected_candidate.json",
    selection
)

data.to_csv(
    OUT / "matched_validation_predictions.csv.gz",
    index=False,
    compression="gzip"
)

print("===== FINAL INTEGRITY VERIFICATION =====")

verify(snapshot)
verify(protected)
verify(frozen)
verify(training_sources)
verify(mixed_sources)

print("[PASS] All previous artifacts unchanged")

report = {
    "completed_implementation_step": "88E",
    "validation_parents": 16,
    "historical_validation_targets": 212171,
    "mixed_motion_validation_targets": 147398,
    "total_validation_targets": len(data),
    "recovery_conditioned_targets": int(eligible.sum()),
    "compared_models": 3,
    "calibration_folds": 4,
    "feasible_candidates": int(len(feasible)),
    "selected_candidate": selected,
    "development_gate_passed": bool(len(feasible)),
    "v4_historical_ap":
        score(reference, "historical", "average_precision"),
    "v4_mixed_motion_ap":
        score(reference, "mixed_motion", "average_precision"),
    "selected_historical_ap":
        score(selected, "historical", "average_precision"),
    "selected_mixed_motion_ap":
        score(selected, "mixed_motion", "average_precision"),
    "previous_artifacts_unchanged": True,
    "independent_test_loaded": False,
    "model_retraining_performed": False,
    "recovery_availability_verified": False,
    "real_world_safety_certified": False,
    "all_implementation_checks_passed": True,
    "execution_seconds": time.perf_counter() - started
}

save(
    OUT / "verification.json",
    report
)

print(json.dumps(report, indent=4))

if len(feasible):

    print("[PASS] Improved predictor selected for recovery testing")

else:

    print("[INFO] No candidate satisfies every predictive gate")

    print("[INFO] Original V4 retained")

print("=" * 65)
print("STEP 88E COMPLETED SUCCESSFULLY")
print("=" * 65)
