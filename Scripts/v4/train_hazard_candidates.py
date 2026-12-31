import sys
import json
import time
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    precision_recall_curve,
    f1_score,
    accuracy_score
)

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "Scripts/v3"))
sys.path.insert(0, str(ROOT / "Scripts/v4"))

from recurrence_hazard_features import (
    encode_features,
    feature_names
)

from risk_calibration import apply_calibration

OUT = ROOT / "Results/v4/training"

MODEL_DIR = ROOT / "Models/v4/candidates"

VARIANTS = [
    "legacy_short",
    "legacy_full",
    "target_local",
    "target_cross",
    "hybrid"
]

HOLDOUT = [
    "holdout_weibull",
    "holdout_cross_sensor_cascade"
]

PARAMETERS = {
    "learning_rate": 0.08,
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 80,
    "l2_regularization": 2.0,
    "early_stopping": False,
    "random_state": 42
}


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


print("===== MATCHED DEVELOPMENT DATA =====")

sources = {
    "original":
        ROOT / "Datasets/processed/research_dataset/dataset_manifest.csv",

    "v2_augmented":
        ROOT / "Datasets/processed/v2_augmentation/augmentation_manifest.csv",

    "v4_diverse":
        ROOT / "Datasets/processed/v4/diverse_faults/dataset_manifest.csv"
}

manifests = []

for dataset, path in sources.items():

    table = pd.read_csv(path)

    table = table[
        table["split"].isin([
            "train", "validation"
        ])
    ].copy()

    table["dataset"] = dataset

    manifests.append(table)

manifest = pd.concat(
    manifests,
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

assert not (
    (manifest["split"] == "train")
    & manifest["scenario"].isin(HOLDOUT)
).any()

print("[PASS] Parent episode separation")
print("[PASS] Held-out fault families excluded from training")
print("[PASS] Previous test observations excluded")


def prepare(split):

    hybrid_blocks = []
    full_blocks = []
    metadata = []

    selected = manifest[
        manifest["split"] == split
    ]

    for number, entry in enumerate(
        selected.to_dict("records"),
        start=1
    ):

        observation_path = (
            ROOT / entry["observation_path"]
        )

        label_path = (
            ROOT / entry["label_path"]
        )

        if entry["dataset"] == "v4_diverse":

            assert sha256(
                observation_path
            ) == entry["observation_sha256"]

            assert sha256(
                label_path
            ) == entry["label_sha256"]

        with np.load(
            observation_path,
            allow_pickle=False
        ) as file:

            x = file["x"]

        with np.load(
            label_path,
            allow_pickle=False
        ) as file:

            target = file["recurrence_target"]

        t, s = np.where(
            target >= 0
        )

        if len(t) == 0:
            continue

        y = target[t, s].astype(
            np.int8
        )

        assert np.isin(
            y, [0, 1]
        ).all()

        hybrid = encode_features(
            x, t, s,
            "hybrid"
        )

        full = encode_features(
            x, t, s,
            "legacy_full"
        )

        hybrid_blocks.append(hybrid)

        full_blocks.append(full)

        metadata.append(
            pd.DataFrame({
                "episode_id":
                    entry["episode_id"],

                "parent_episode_id":
                    entry["parent_episode_id"],

                "dataset":
                    entry["dataset"],

                "scenario":
                    entry["scenario"],

                "frame": t,

                "sensor_index": s,

                "target": y
            })
        )

        if number % 20 == 0:

            print(
                split,
                "| Episodes:",
                number,
                "/",
                len(selected),
                flush=True
            )

    hybrid = np.concatenate(
        hybrid_blocks
    )

    full = np.concatenate(
        full_blocks
    )

    meta = pd.concat(
        metadata,
        ignore_index=True
    )

    assert len(hybrid) == len(full) == len(meta)

    assert not meta.duplicated([
        "episode_id",
        "frame",
        "sensor_index"
    ]).any()

    local_count = len(
        feature_names("target_local")
    )

    cross_count = len(
        feature_names("target_cross")
    )

    features = {
        "hybrid": hybrid,
        "legacy_full": full,
        "legacy_short": hybrid[:, -102:],
        "target_local": hybrid[:, :local_count],
        "target_cross": hybrid[:, :cross_count]
    }

    for name, matrix in features.items():

        assert matrix.shape[1] == len(
            feature_names(name)
        )

    print(
        "[PASS]",
        split,
        "| Targets:",
        len(meta),
        "| Positives:",
        int(meta["target"].sum()),
        flush=True
    )

    return features, meta


X, train = prepare("train")

V, validation = prepare("validation")

y = train["target"].to_numpy()

vy = validation["target"].to_numpy()


print("===== DOMAIN-BALANCED SAMPLE WEIGHTS =====")

corpus_count = train["dataset"].nunique()

family_count = train.groupby(
    "dataset"
)["scenario"].transform("nunique")

parent_count = train.groupby([
    "dataset",
    "scenario"
])["parent_episode_id"].transform("nunique")

sample_count = train.groupby([
    "dataset",
    "scenario",
    "parent_episode_id"
])["target"].transform("size")

weights = (
    1.0 /
    (
        corpus_count
        * family_count.to_numpy()
        * parent_count.to_numpy()
        * sample_count.to_numpy()
    )
)

weights *= len(weights) / weights.sum()

assert np.isfinite(weights).all()

assert (weights > 0).all()

weight_table = train[[
    "dataset",
    "scenario",
    "parent_episode_id"
]].copy()

weight_table["weight"] = weights

weight_summary = weight_table.groupby(
    "dataset",
    as_index=False
).agg(
    samples=("weight", "size"),
    total_weight=("weight", "sum"),
    parents=("parent_episode_id", "nunique")
)

assert np.allclose(
    weight_summary["total_weight"],
    len(weights) / corpus_count
)

weight_summary.to_csv(
    OUT / "training_domain_weights.csv",
    index=False
)

print(
    weight_summary.round(4).to_string(
        index=False
    )
)


print("===== TRAINING FIVE MATCHED CANDIDATES =====")

probabilities = {}

candidate_checkpoints = {}

durations = {}

for variant in VARIANTS:

    name = "v4_" + variant

    print(
        "\nTraining:",
        name,
        "| Features:",
        X[variant].shape[1],
        flush=True
    )

    start = time.perf_counter()

    model = HistGradientBoostingClassifier(
        **PARAMETERS
    )

    model.fit(
        X[variant],
        y,
        sample_weight=weights
    )

    probabilities[name] = model.predict_proba(
        V[variant]
    )[:, 1]

    durations[name] = (
        time.perf_counter() - start
    )

    checkpoint = {
        "model": model,
        "variant": variant,
        "feature_names": feature_names(variant),
        "training_prior": float(y.mean()),
        "parameters": PARAMETERS,
        "selection_split": "validation"
    }

    path = MODEL_DIR / f"{name}.joblib"

    joblib.dump(
        checkpoint,
        path
    )

    loaded = joblib.load(path)

    assert np.allclose(
        loaded["model"].predict_proba(
            V[variant][:200]
        ),
        model.predict_proba(
            V[variant][:200]
        )
    )

    candidate_checkpoints[name] = path

    print(
        "[PASS]", name,
        "| AP:",
        round(
            average_precision_score(
                vy,
                probabilities[name]
            ),
            4
        ),
        "| Seconds:",
        round(durations[name], 2),
        flush=True
    )


print("===== EXISTING MODEL REFERENCES =====")

references = {
    "reference_short":
        ROOT / "Models/baseline_prediction/gradient_boosting.joblib",

    "reference_v1":
        ROOT / "Models/proposed/history_aware_recurrence.joblib",

    "reference_v2":
        ROOT / "Models/v2/robust_predictor.joblib"
}

for name, path in references.items():

    loaded = joblib.load(path)

    variant = (
        "legacy_short"
        if name == "reference_short"
        else "legacy_full"
    )

    if name == "reference_v2":

        variant = (
            "legacy_full"
            if loaded["include_memory"]
            else "legacy_short"
        )

    probabilities[name] = loaded[
        "model"
    ].predict_proba(
        V[variant]
    )[:, 1]

calibration = json.loads(
    (
        ROOT /
        "Models/v3/calibration/proposed_v1.json"
    ).read_text()
)

probabilities["reference_v3"] = apply_calibration(
    probabilities["reference_v1"],
    calibration
)

probabilities["training_prior"] = np.full(
    len(vy),
    float(y.mean())
)


print("===== GROUPED DEVELOPMENT MODEL SELECTION =====")

domains = (
    validation["dataset"]
    + "|"
    + validation["scenario"]
).to_numpy()

holdout_mask = validation[
    "scenario"
].isin(HOLDOUT).to_numpy()

assert holdout_mask.any()

comparison = []
domain_rows = []

for name, p in probabilities.items():

    assert np.isfinite(p).all()

    assert ((p >= 0) & (p <= 1)).all()

    skills = []
    holdout_skills = []

    for domain in sorted(set(domains)):

        mask = domains == domain

        domain_y = vy[mask]

        if np.unique(domain_y).size < 2:
            continue

        prevalence = float(
            domain_y.mean()
        )

        ap = average_precision_score(
            domain_y,
            p[mask]
        )

        skill = (
            ap - prevalence
        ) / (
            1 - prevalence
        )

        skills.append(skill)

        if np.all(holdout_mask[mask]):

            holdout_skills.append(skill)

        domain_rows.append({
            "model": name,
            "domain": domain,
            "targets": int(mask.sum()),
            "prevalence": prevalence,
            "average_precision": ap,
            "ap_skill": skill,
            "brier_score": brier_score_loss(
                domain_y,
                p[mask]
            )
        })

    assert len(holdout_skills) == 2

    mean_skill = float(
        np.mean(skills)
    )

    worst_skill = float(
        np.min(skills)
    )

    holdout_skill = float(
        np.mean(holdout_skills)
    )

    robust_score = (
        0.5 * mean_skill
        + 0.3 * worst_skill
        + 0.2 * holdout_skill
    )

    precision, recall, thresholds = (
        precision_recall_curve(vy, p)
    )

    objective = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(
            precision[:-1] + recall[:-1],
            1e-12
        )
    )

    threshold = float(
        thresholds[np.argmax(objective)]
    )

    comparison.append({
        "model": name,

        "average_precision":
            average_precision_score(vy, p),

        "holdout_ap":
            average_precision_score(
                vy[holdout_mask],
                p[holdout_mask]
            ),

        "roc_auc":
            roc_auc_score(vy, p),

        "brier_score":
            brier_score_loss(vy, p),

        "accuracy":
            accuracy_score(vy, p >= threshold),

        "f1":
            f1_score(vy, p >= threshold),

        "mean_domain_skill": mean_skill,

        "worst_domain_skill": worst_skill,

        "holdout_mean_skill": holdout_skill,

        "robust_selection_score": robust_score,

        "threshold": threshold,

        "training_seconds":
            durations.get(name, 0)
    })

table = pd.DataFrame(
    comparison
).sort_values(
    "robust_selection_score",
    ascending=False
)

table.to_csv(
    OUT / "candidate_comparison.csv",
    index=False
)

pd.DataFrame(domain_rows).to_csv(
    OUT / "domain_metrics.csv",
    index=False
)

print(
    table.round(4).to_string(
        index=False
    )
)

best_new = table[
    table["model"].str.startswith("v4_")
].iloc[0]

best_reference = table[
    table["model"].str.startswith("reference_")
].iloc[0]

development_gate = bool(
    best_new["robust_selection_score"]
    > best_reference["robust_selection_score"]

    and best_new["holdout_mean_skill"]
    > best_reference["holdout_mean_skill"]

    and best_new["average_precision"]
    >= best_reference["average_precision"]
)

selected_name = str(
    best_new["model"]
)

selected = joblib.load(
    candidate_checkpoints[selected_name]
)

selected.update({
    "selected_candidate": selected_name,

    "threshold": float(
        best_new["threshold"]
    ),

    "development_gate_passed": development_gate,

    "independent_evaluation_required": True
})

selected_path = (
    ROOT / "Models/v4/selected_predictor.joblib"
)

joblib.dump(
    selected,
    selected_path
)

reloaded = joblib.load(selected_path)

assert np.allclose(
    reloaded["model"].predict_proba(
        V[reloaded["variant"]][:200]
    ),
    selected["model"].predict_proba(
        V[selected["variant"]][:200]
    )
)

for name, p in probabilities.items():

    validation[name] = p

validation.to_csv(
    OUT / "validation_predictions.csv.gz",
    index=False,
    compression="gzip"
)

report = {
    "completed_implementation_step": 70,

    "training_targets": len(train),

    "validation_targets": len(validation),

    "training_parent_episodes":
        len(train_parents),

    "validation_parent_episodes":
        len(validation_parents),

    "trained_candidates": 5,

    "reference_predictors": 4,

    "selected_candidate": selected_name,

    "selected_feature_variant":
        selected["variant"],

    "selected_average_precision":
        float(best_new["average_precision"]),

    "selected_holdout_ap":
        float(best_new["holdout_ap"]),

    "best_reference":
        str(best_reference["model"]),

    "best_reference_ap":
        float(best_reference["average_precision"]),

    "best_reference_holdout_ap":
        float(best_reference["holdout_ap"]),

    "development_gate_passed":
        development_gate,

    "selection_split": "validation",

    "model_sha256":
        sha256(selected_path),

    "previous_test_observations_loaded": False,

    "new_independent_test_required": True,

    "deployment_replacement_approved": False,

    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print("===== FINAL MODEL SELECTION =====")

print(json.dumps(report, indent=4))

if development_gate:

    print(
        "[PASS] New candidate satisfies "
        "the development improvement gate"
    )

else:

    print(
        "[INFO] New candidate retained for comparison; "
        "development superiority not established."
    )

print("STEP 70 COMPLETED SUCCESSFULLY")
