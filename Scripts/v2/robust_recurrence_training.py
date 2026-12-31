import sys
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
    brier_score_loss,
    precision_recall_curve,
    f1_score
)

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import build_features

DATA = ROOT / "Datasets/processed/research_dataset"
AUG = ROOT / "Datasets/processed/v2_augmentation"
OUT = ROOT / "Results/v2/robust_prediction"

SENSORS = ["camera", "lidar", "radar"]

TRAIN_FAMILIES = [
    "variable_renewal",
    "correlated_bursts",
    "degradation_cycles"
]

SHIFT_FAMILY = "alternating_regimes"

protected = [
    DATA / "dataset_manifest.csv",
    DATA / "training_scaler.json",
    ROOT / "Models/proposed/history_aware_recurrence.joblib",
    ROOT / "Models/baseline_prediction/gradient_boosting.joblib",
    ROOT / "Configs/recovery_policy.json",
    ROOT / "Configs/v2/adaptive_recovery.json"
]

hashes = {
    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in protected
}

manifest = pd.read_csv(DATA / "dataset_manifest.csv")

development = manifest[
    manifest["split"].isin(["train", "validation"])
].copy()

train_parents = set(
    development.loc[
        development.split == "train",
        "parent_episode_id"
    ]
)

validation_parents = set(
    development.loc[
        development.split == "validation",
        "parent_episode_id"
    ]
)

assert train_parents.isdisjoint(validation_parents)

scaler = json.loads(
    (DATA / "training_scaler.json").read_text()
)

assert set(scaler["fit_episode_ids"]) == train_parents

print("[PASS] Independent development split separation")

def schedule(n, family, rng):

    severity = np.zeros((n, 3), dtype=np.float32)
    mode = np.zeros((n, 3), dtype=np.int8)

    def event(sensor, start, duration, dropout):

        end = min(n, start + duration)

        if end <= start:
            return

        length = end - start

        if dropout:
            values = np.ones(length, dtype=np.float32)
            kind = 1
        else:
            peak = rng.uniform(0.60, 0.99)

            values = np.full(length, peak)
            kind = 2

        old = severity[start:end, sensor]

        update = values > old

        severity[start:end, sensor] = np.maximum(
            old, values
        )

        mode[start:end, sensor][update] = kind

    start = int(rng.integers(70, 150))
    sensor = int(rng.integers(0, 3))

    while start < n - 45:

        duration = int(rng.integers(5, 35))

        if family == "variable_renewal":

            event(
                sensor, start, duration,
                rng.random() < 0.65
            )

            gap = (
                rng.integers(5, 30)
                if rng.random() < 0.6
                else rng.integers(40, 160)
            )

        elif family == "correlated_bursts":

            selected = rng.choice(
                3,
                size=int(rng.integers(2, 4)),
                replace=False
            )

            for j in selected:

                event(
                    int(j),
                    start + int(rng.integers(0, 5)),
                    duration,
                    rng.random() < 0.75
                )

            gap = (
                rng.integers(5, 25)
                if rng.random() < 0.7
                else rng.integers(50, 140)
            )

        elif family == "degradation_cycles":

            duration = int(rng.integers(25, 90))

            end = min(n, start + duration)

            length = end - start

            rise = max(1, length // 2)

            values = np.concatenate([
                np.linspace(0.10, 0.95, rise),
                np.linspace(
                    0.95, 0.10, length - rise
                )
            ])

            severity[start:end, sensor] = values
            mode[start:end, sensor] = 2

            gap = rng.integers(8, 100)

        elif family == SHIFT_FAMILY:

            sensor = (sensor + 1) % 3

            event(
                sensor, start, duration,
                rng.random() < 0.5
            )

            if rng.random() < 0.4:
                event(
                    (sensor + 1) % 3,
                    start + duration // 2,
                    duration,
                    True
                )

            gap = (
                rng.integers(5, 18)
                if (start // 200) % 2 == 0
                else rng.integers(50, 180)
            )

        else:
            raise ValueError(family)

        start += duration + int(gap)

    return severity, mode

def apply_faults(original, severity, mode):

    x = original.copy()

    for j, sensor in enumerate(SENSORS):

        dropout = mode[:, j] == 1

        x[dropout, j, :4] = 0

        degraded = (
            (mode[:, j] == 2)
            & (original[:, j, 3] >= 0.5)
        )

        params = scaler["sensor_parameters"][sensor]

        qp = params["quality"]
        bp = params["bytes"]

        quality = np.maximum(
            np.expm1(
                original[degraded, j, 2] * qp["scale"]
                + qp["median"]
            ),
            0
        )

        quality *= 1.0 - 0.8 * severity[degraded, j]

        if sensor != "camera":

            quality = np.floor(quality)

            raw_bytes = quality * 16

            x[degraded, j, 1] = (
                np.log1p(raw_bytes) - bp["median"]
            ) / bp["scale"]

        x[degraded, j, 2] = (
            np.log1p(quality) - qp["median"]
        ) / qp["scale"]

    assert np.isfinite(x).all()

    assert np.array_equal(
        x[:, :, 4], original[:, :, 4]
    )

    return x

def labels(severity):

    active = severity >= 0.5

    onset = active & ~np.vstack([
        np.zeros((1, 3), dtype=bool),
        active[:-1]
    ])

    target = np.full(active.shape, -1, dtype=np.int8)

    for s in range(3):

        seen_failure = False
        healthy_streak = 0

        for t in range(len(active)):

            if active[t, s]:
                seen_failure = True
                healthy_streak = 0
            else:
                healthy_streak += 1

            eligible = (
                seen_failure
                and not active[t, s]
                and healthy_streak >= 5
                and t >= 59
                and t + 20 < len(active)
            )

            if eligible:
                target[t, s] = int(
                    onset[t + 1:t + 21, s].any()
                )

    assert not np.any(
        (target >= 0) & active
    )

    return active, onset, target

print("===== GENERATING DIVERSE DEVELOPMENT FAULTS =====")

healthy = development[
    development["scenario"] == "healthy"
]

generated = []

for row in healthy.to_dict("records"):

    with np.load(
        row["observation_path"],
        allow_pickle=False
    ) as file:
        original = file["x"].copy()

    families = TRAIN_FAMILIES.copy()

    if row["split"] == "validation":
        families.append(SHIFT_FAMILY)

    for family in families:

        name = (
            row["parent_episode_id"] + "__v2_" + family
        )

        seed = int.from_bytes(
            hashlib.sha256(
                name.encode("utf-8")
            ).digest()[:8], "little"
        )

        rng = np.random.default_rng(seed)

        severity, mode = schedule(
            len(original), family, rng
        )

        x = apply_faults(
            original, severity, mode
        )

        active, onset, target = labels(severity)

        folder = AUG / row["split"] / name

        folder.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            folder / "observations.npz", x=x
        )

        np.savez_compressed(
            folder / "labels.npz",
            severity=severity,
            fault_mode=mode,
            failure_active=active,
            failure_onset=onset,
            recovery_eligible=target >= 0,
            recurrence_target=target
        )

        generated.append({
            "episode_id": name,
            "parent_episode_id": row["parent_episode_id"],
            "scenario": family,
            "split": row["split"],
            "observation_path": str(
                (folder / "observations.npz").relative_to(ROOT)
            ),
            "label_path": str(
                (folder / "labels.npz").relative_to(ROOT)
            ),
            "eligible_targets": int((target >= 0).sum()),
            "positive_targets": int((target == 1).sum())
        })

augmented = pd.DataFrame(generated)

assert not (
    (augmented["split"] == "train")
    & (augmented["scenario"] == SHIFT_FAMILY)
).any()

augmented.to_csv(
    AUG / "augmentation_manifest.csv", index=False
)

print(
    augmented.groupby(["split", "scenario"])[
        ["eligible_targets", "positive_targets"]
    ].sum()
)

combined = pd.concat(
    [development, augmented],
    ignore_index=True
)

def prepare(split):

    full, short, targets, domains = [], [], [], []

    selected = combined[
        combined["split"] == split
    ]

    for row in selected.to_dict("records"):

        with np.load(
            row["observation_path"],
            allow_pickle=False
        ) as file:
            x = file["x"]

        with np.load(
            row["label_path"],
            allow_pickle=False
        ) as file:
            target = file["recurrence_target"]

        time_index, sensor_index = np.where(
            target >= 0
        )

        if len(time_index) == 0:
            continue

        full.append(
            build_features(
                x, time_index, sensor_index,
                include_memory=True
            )
        )

        short.append(
            build_features(
                x, time_index, sensor_index,
                include_memory=False
            )
        )

        targets.append(
            target[time_index, sensor_index]
        )

        domains.extend(
            [row["scenario"]] * len(time_index)
        )

    return (
        np.concatenate(full),
        np.concatenate(short),
        np.concatenate(targets),
        np.asarray(domains)
    )

print("===== BUILDING DEVELOPMENT FEATURES =====")

xf, xs, y, train_domains = prepare("train")

vf, vs, vy, validation_domains = prepare("validation")

assert np.unique(y).size == 2
assert np.unique(vy).size == 2

print("Training targets:", len(y))
print("Validation targets:", len(vy))

print("===== DOMAIN-BALANCED TRAINING =====")

weights = np.ones(len(y))

for domain in np.unique(train_domains):

    mask = train_domains == domain

    weights[mask] = 1.0 / mask.sum()

weights *= len(weights) / weights.sum()

original_full = joblib.load(protected[2])["model"]
original_short = joblib.load(protected[3])["model"]

balanced_full = clone(original_full).set_params(
    random_state=42,
    early_stopping=False
)

balanced_short = clone(original_short).set_params(
    random_state=42,
    early_stopping=False
)

balanced_full.fit(xf, y, sample_weight=weights)

print("[PASS] Augmented full-history model trained")

balanced_short.fit(xs, y, sample_weight=weights)

print("[PASS] Augmented short-history model trained")

candidates = {
    "original_full": (original_full, True),
    "original_short": (original_short, False),
    "augmented_full": (balanced_full, True),
    "augmented_short": (balanced_short, False)
}

print("===== VALIDATION MODEL COMPARISON =====")

results = []
domain_results = []

for name, (model, memory) in candidates.items():

    probability = model.predict_proba(
        vf if memory else vs
    )[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        vy, probability
    )

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(
            precision[:-1] + recall[:-1], 1e-12
        )
    )

    threshold = float(thresholds[np.argmax(f1)])

    skills = []

    for domain in np.unique(validation_domains):

        mask = validation_domains == domain

        domain_y = vy[mask]

        if np.unique(domain_y).size < 2:

            domain_results.append({
                "candidate": name,
                "domain": domain,
                "samples": int(mask.sum()),
                "evaluable_ap": False
            })

            continue

        prevalence = float(domain_y.mean())

        ap = average_precision_score(
            domain_y, probability[mask]
        )

        skill = (ap - prevalence) / (1 - prevalence)

        skills.append(skill)

        domain_results.append({
            "candidate": name,
            "domain": domain,
            "samples": int(mask.sum()),
            "evaluable_ap": True,
            "average_precision": ap,
            "prevalence": prevalence,
            "ap_skill": skill
        })

    score = (
        0.7 * np.mean(skills)
        + 0.3 * np.min(skills)
    )

    results.append({
        "candidate": name,
        "include_memory": memory,
        "average_precision": average_precision_score(
            vy, probability
        ),
        "roc_auc": roc_auc_score(vy, probability),
        "f1": f1_score(vy, probability >= threshold),
        "brier_score": brier_score_loss(vy, probability),
        "mean_domain_skill": float(np.mean(skills)),
        "worst_domain_skill": float(np.min(skills)),
        "selection_score": float(score),
        "threshold": threshold
    })

table = pd.DataFrame(results).sort_values(
    "selection_score", ascending=False
)

table.to_csv(
    OUT / "candidate_comparison.csv", index=False
)

pd.DataFrame(domain_results).to_csv(
    OUT / "domain_metrics.csv", index=False
)

selected = table.iloc[0].to_dict()

selected_name = selected["candidate"]

model, memory = candidates[selected_name]

checkpoint = {
    "model": model,
    "include_memory": memory,
    "selected_candidate": selected_name,
    "threshold": float(selected["threshold"]),
    "selection_split": "validation"
}

model_path = ROOT / "Models/v2/robust_predictor.joblib"

joblib.dump(checkpoint, model_path)

print("===== FROZEN PREDICTOR VERIFICATION =====")

loaded = joblib.load(model_path)

sample = vf[:200] if memory else vs[:200]

assert np.allclose(
    loaded["model"].predict_proba(sample),
    model.predict_proba(sample)
)

for path in protected:

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == hashes[str(path)]

report = {
    "training_targets": len(y),
    "validation_targets": len(vy),
    "training_parent_episodes": len(train_parents),
    "validation_parent_episodes": len(validation_parents),
    "augmented_episodes": len(augmented),
    "training_fault_families": TRAIN_FAMILIES,
    "untrained_validation_family": SHIFT_FAMILY,
    "selected_candidate": selected_name,
    "include_memory": memory,
    "selection_split": "validation",
    "selection_score": float(selected["selection_score"]),
    "prediction_threshold": float(selected["threshold"]),
    "model_sha256": hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest(),
    "heldout_tests_loaded": False,
    "new_independent_test_required": True,
    "original_artifacts_unchanged": True,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=2)
)

(ROOT / "Configs/v2/robust_predictor.json").write_text(
    json.dumps(report, indent=2)
)

print(table.to_string(index=False))

print(json.dumps(report, indent=2))

print("STEP 44 ROBUST PREDICTION IMPLEMENTATION PASSED")
