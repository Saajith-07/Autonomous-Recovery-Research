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
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss
)

from recurrence_memory import build_features

ROOT = Path.cwd()

DATA = ROOT / "Datasets/processed/research_dataset"
MODELS = ROOT / "Models/robust"
OUTPUT = ROOT / "Results/robust"

MODELS.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


protected = sorted(
    (ROOT / "Models/ablation").glob("*.joblib")
)

protected += sorted(
    (ROOT / "Models/proposed").glob("*.joblib")
)

protected_hashes = {
    str(p): sha256(p)
    for p in protected
}

print("=" * 65)
print("ROBUST SENSOR RECURRENCE PREDICTION")
print("=" * 65)

print("\n===== EXISTING MODEL PROTECTION =====")

print("Protected model files:", len(protected))

assert len(protected) >= 6


def resolve_path(value):

    path = Path(str(value))

    for p in [
        path,
        ROOT / path,
        DATA / path
    ]:

        if p.is_file():
            return p

    raise FileNotFoundError(str(path))


def feature_matrix(x, t, s):

    try:

        X = np.asarray(
            build_features(
                x, t, s,
                include_memory=True
            )
        )

        if X.shape == (len(t), 160):
            return X

        if X.shape == (160, len(t)):
            return X.T

    except (ValueError, TypeError, IndexError):
        pass

    X = np.asarray([
        build_features(
            x,
            int(ti),
            int(si),
            include_memory=True
        )
        for ti, si in zip(t, s)
    ])

    assert X.shape == (len(t), 160)

    return X


def load_split(split):

    assert split in ["train", "validation"]

    rows = manifest[
        manifest.split == split
    ]

    matrices = []
    labels = []
    metadata = []

    for count, (_, row) in enumerate(
        rows.iterrows(), start=1
    ):

        with np.load(
            resolve_path(row.observation_path),
            allow_pickle=False
        ) as file:

            x = file["x"]

        with np.load(
            resolve_path(row.label_path),
            allow_pickle=False
        ) as file:

            target = file["recurrence_target"]

        t, s = np.where(target >= 0)

        if len(t) == 0:
            continue

        X = feature_matrix(x, t, s)

        y = target[t, s].astype(np.int8)

        assert np.isfinite(X).all()
        assert np.isin(y, [0, 1]).all()

        matrices.append(
            X.astype(np.float32)
        )

        labels.append(y)

        metadata.append(pd.DataFrame({
            "episode_id": row.episode_id,
            "parent_episode_id": row.parent_episode_id,
            "scenario": row.scenario,
            "map": row["map"],
            "weather": row.weather,
            "sensor_index": s,
            "frame_index": t
        }))

        if count % 10 == 0 or count == len(rows):

            print(
                split,
                "| Episodes:",
                count,
                "/",
                len(rows),
                flush=True
            )

    return (
        np.concatenate(matrices),
        np.concatenate(labels),
        pd.concat(metadata, ignore_index=True)
    )


print("\n===== TRAINING AND VALIDATION DATA =====")

X_train, y_train, train_meta = load_split("train")
X_val, y_val, val_meta = load_split("validation")

assert len(y_train) == 63537
assert len(y_val) == 42593

assert set(
    train_meta.parent_episode_id
).isdisjoint(
    set(val_meta.parent_episode_id)
)

print("Training samples:", len(y_train))
print("Validation samples:", len(y_val))
print("[PASS] Independent parent episode separation")
print("[PASS] Existing test observations not loaded")


print("\n===== DOMAIN-BALANCED SAMPLE WEIGHTS =====")

group_count = train_meta.groupby(
    ["scenario", "parent_episode_id"]
)["episode_id"].transform("size")

parent_count = train_meta.groupby(
    "scenario"
)["parent_episode_id"].transform("nunique")

weights = (
    1.0 /
    (
        group_count.to_numpy(dtype=float)
        *
        parent_count.to_numpy(dtype=float)
    )
)

weights /= weights.mean()

assert np.isfinite(weights).all()
assert (weights > 0).all()

balance_report = train_meta.copy()

balance_report["weight"] = weights

domain_summary = balance_report.groupby(
    "scenario"
).agg(
    samples=("weight", "size"),
    total_weight=("weight", "sum"),
    parent_episodes=("parent_episode_id", "nunique")
).reset_index()

assert np.allclose(
    domain_summary.total_weight,
    domain_summary.total_weight.iloc[0]
)

print(
    domain_summary.round(3)
    .to_string(index=False)
)

domain_summary.to_csv(
    OUTPUT / "training_domain_weights.csv",
    index=False
)

print("[PASS] Equal total weight per represented fault scenario")


print("\n===== LOADING ORIGINAL ARCHITECTURES =====")

source_names = {
    "full": "full_proposed",
    "short": "without_recurrence_memory",
    "compact": "without_temporal_statistics"
}

components = {}

for short_name, file_name in source_names.items():

    source = joblib.load(
        ROOT / "Models/ablation" /
        (file_name + ".joblib")
    )

    indices = np.asarray(
        source["feature_indices"]
    )

    components["original_" + short_name] = {
        "model": source["model"],
        "feature_indices": indices
    }

    print(
        "[PASS]",
        short_name,
        "| Features:", len(indices)
    )


print("\n===== TRAINING DOMAIN-BALANCED CLASSIFIERS =====")

for name in source_names:

    original = components[
        "original_" + name
    ]

    indices = original["feature_indices"]

    model = clone(
        original["model"]
    )

    model.fit(
        X_train[:, indices],
        y_train,
        sample_weight=weights
    )

    balanced = {
        "model": model,
        "feature_indices": indices
    }

    components[
        "balanced_" + name
    ] = balanced

    joblib.dump(
        balanced,
        MODELS /
        ("balanced_" + name + ".joblib")
    )

    print(
        "[PASS] Balanced model trained:",
        name
    )


print("\n===== VALIDATION COMPONENT PREDICTIONS =====")

probabilities = {}

for name, component in components.items():

    p = component["model"].predict_proba(
        X_val[:, component["feature_indices"]]
    )[:, 1]

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    probabilities[name] = p

    print(
        name,
        "| AP:",
        round(
            average_precision_score(y_val, p),
            4
        )
    )


print("\n===== FIXED ENSEMBLE CONFIGURATIONS =====")

candidates = {
    "original_full": {
        "original_full": 1.0
    },

    "original_short": {
        "original_short": 1.0
    },

    "original_compact": {
        "original_compact": 1.0
    },

    "balanced_full": {
        "balanced_full": 1.0
    },

    "balanced_short": {
        "balanced_short": 1.0
    },

    "balanced_compact": {
        "balanced_compact": 1.0
    },

    "original_full_short_blend": {
        "original_full": 0.6,
        "original_short": 0.4
    },

    "balanced_full_short_blend": {
        "balanced_full": 0.6,
        "balanced_short": 0.4
    },

    "balanced_three_model_ensemble": {
        "balanced_full": 0.4,
        "balanced_short": 0.3,
        "balanced_compact": 0.3
    },

    "hybrid_robust_ensemble": {
        "original_full": 0.3,
        "balanced_full": 0.3,
        "balanced_short": 0.2,
        "balanced_compact": 0.2
    },

    "compact_short_ensemble": {
        "balanced_compact": 0.6,
        "balanced_short": 0.4
    }
}

domains = []

for column in ["scenario", "weather", "map"]:

    for value, group in val_meta.groupby(column):

        indices = group.index.to_numpy()

        y = y_val[indices]

        # Exclude insufficient or single-class groups
        # from the domain ranking criterion.

        if (
            len(indices) < 100
            or int(y.sum()) < 10
            or int((1 - y).sum()) < 10
        ):
            continue

        domains.append(
            (column, str(value), indices)
        )

assert len(domains) > 0

print("Evaluable validation domains:", len(domains))


def choose_threshold(y, p):

    precision, recall, thresholds = (
        precision_recall_curve(y, p)
    )

    f1 = (
        2 * precision[:-1] * recall[:-1]
        /
        np.maximum(
            precision[:-1] + recall[:-1],
            1e-12
        )
    )

    return float(
        thresholds[np.argmax(f1)]
    )


candidate_results = []
domain_results = []
candidate_predictions = {}

reference_ap = average_precision_score(
    y_val,
    probabilities["original_full"]
)

for name, mixture in candidates.items():

    assert np.isclose(
        sum(mixture.values()),
        1.0
    )

    p = sum(
        coefficient * probabilities[component]
        for component, coefficient in mixture.items()
    )

    candidate_predictions[name] = p

    threshold = choose_threshold(y_val, p)

    decisions = (
        p >= threshold
    ).astype(np.int8)

    domain_skills = []

    for category, domain, indices in domains:

        y = y_val[indices]

        prevalence = float(y.mean())

        ap = average_precision_score(
            y, p[indices]
        )

        # AP skill relative to the positive class prior.

        skill = (
            (ap - prevalence)
            /
            (1.0 - prevalence)
        )

        domain_skills.append(skill)

        domain_results.append({
            "candidate": name,
            "domain_category": category,
            "domain": domain,
            "samples": len(indices),
            "positive_prevalence": prevalence,
            "average_precision": ap,
            "ap_skill": skill
        })

    overall_ap = average_precision_score(
        y_val, p
    )

    mean_skill = float(
        np.mean(domain_skills)
    )

    worst_skill = float(
        np.min(domain_skills)
    )

    robust_score = (
        0.5 * mean_skill
        +
        0.5 * worst_skill
    )

    candidate_results.append({
        "candidate": name,

        "components": len(mixture),

        "average_precision": overall_ap,

        "roc_auc": roc_auc_score(
            y_val, p
        ),

        "f1": f1_score(
            y_val, decisions
        ),

        "precision": precision_score(
            y_val, decisions,
            zero_division=0
        ),

        "recall": recall_score(
            y_val, decisions,
            zero_division=0
        ),

        "brier_score": brier_score_loss(
            y_val, p
        ),

        "mean_domain_ap_skill": mean_skill,

        "worst_domain_ap_skill": worst_skill,

        "robust_selection_score": robust_score,

        "threshold": threshold,

        "eligible_for_selection": (
            overall_ap >= reference_ap - 0.025
        )
    })


print("\n===== ROBUST VALIDATION MODEL SELECTION =====")

result_df = pd.DataFrame(
    candidate_results
)

result_df = result_df.sort_values(
    [
        "eligible_for_selection",
        "robust_selection_score",
        "average_precision"
    ],
    ascending=False
).reset_index(drop=True)

selected = result_df.iloc[0]

assert bool(
    selected.eligible_for_selection
)

name = str(selected.candidate)

mixture = candidates[name]

threshold = float(selected.threshold)

print(
    result_df[
        [
            "candidate",
            "average_precision",
            "f1",
            "mean_domain_ap_skill",
            "worst_domain_ap_skill",
            "robust_selection_score",
            "eligible_for_selection"
        ]
    ].round(4).to_string(index=False)
)

result_df.to_csv(
    OUTPUT / "validation_candidates.csv",
    index=False
)

pd.DataFrame(domain_results).to_csv(
    OUTPUT / "validation_domain_metrics.csv",
    index=False
)

print("\nSelected candidate:", name)
print("Component weights:", mixture)
print("Prediction threshold:", threshold)


print("\n===== SAVING FROZEN ROBUST PREDICTOR =====")

robust_artifact = {
    "name": "robust_recurrence",
    "selected_candidate": name,
    "threshold": threshold,
    "mixture": mixture,
    "components": {
        component: components[component]
        for component in mixture
    },
    "feature_count": 160,
    "selection_split": "validation"
}

model_path = (
    MODELS / "robust_recurrence.joblib"
)

joblib.dump(
    robust_artifact,
    model_path
)

loaded = joblib.load(model_path)

reloaded_probabilities = np.zeros(
    len(y_val),
    dtype=float
)

for component, coefficient in loaded[
    "mixture"
].items():

    entry = loaded["components"][component]

    reloaded_probabilities += (
        coefficient
        *
        entry["model"].predict_proba(
            X_val[:, entry["feature_indices"]]
        )[:, 1]
    )

np.testing.assert_allclose(
    reloaded_probabilities,
    candidate_predictions[name],
    atol=1e-10
)

print("[PASS] Reloaded model reproduces probabilities")


print("\n===== SAVING ROBUST INFERENCE MODULE =====")

inference_code = '''
import joblib
import numpy as np


class RobustRecurrencePredictor:

    def __init__(self, model_path):

        self.artifact = joblib.load(model_path)

        self.threshold = self.artifact["threshold"]

    def predict_proba(self, X):

        X = np.asarray(X)

        if X.ndim != 2 or X.shape[1] != 160:

            raise ValueError(
                "Expected a matrix with 160 features"
            )

        positive = np.zeros(len(X), dtype=float)

        for name, weight in self.artifact["mixture"].items():

            component = self.artifact["components"][name]

            indices = component["feature_indices"]

            positive += (
                weight
                *
                component["model"].predict_proba(
                    X[:, indices]
                )[:, 1]
            )

        return np.column_stack(
            [1.0 - positive, positive]
        )

    def predict(self, X):

        return (
            self.predict_proba(X)[:, 1]
            >= self.threshold
        ).astype(np.int8)
'''

module_path = (
    ROOT / "Scripts/robust_recurrence.py"
)

module_path.write_text(inference_code)

from robust_recurrence import (
    RobustRecurrencePredictor
)

predictor = RobustRecurrencePredictor(
    model_path
)

np.testing.assert_allclose(
    predictor.predict_proba(X_val[:256])[:, 1],
    candidate_predictions[name][:256],
    atol=1e-10
)

print("[PASS] Reusable inference module verified")


print("\n===== VALIDATION COMPARISON =====")

comparison = result_df[
    result_df.candidate.isin(
        ["original_full", name]
    )
]

print(
    comparison.round(4)
    .to_string(index=False)
)

comparison.to_csv(
    OUTPUT / "original_vs_robust_validation.csv",
    index=False
)


print("\n===== FINAL INTEGRITY VERIFICATION =====")

for path, expected_hash in protected_hashes.items():

    assert sha256(
        Path(path)
    ) == expected_hash

print("[PASS] All original model files preserved")

report = {
    "training_samples": len(y_train),

    "validation_samples": len(y_val),

    "balanced_models_trained": 3,

    "candidate_configurations": len(candidates),

    "validation_domains": len(domains),

    "selected_candidate": name,

    "selected_mixture": mixture,

    "original_validation_ap": float(reference_ap),

    "selected_validation_ap": float(
        selected.average_precision
    ),

    "selected_validation_f1": float(
        selected.f1
    ),

    "selected_robust_score": float(
        selected.robust_selection_score
    ),

    "prediction_threshold": threshold,

    "model_sha256": sha256(model_path),

    "original_models_preserved": True,

    "selection_split": "validation",

    "previous_test_datasets_loaded": False,

    "new_independent_test_required": True,

    "recovery_policy_threshold_frozen": False,

    "all_checks_passed": True
}

with open(
    OUTPUT / "robust_model_verification.json",
    "w"
) as file:

    json.dump(report, file, indent=4)

print(json.dumps(report, indent=4))

print("\nROBUST MODEL DEVELOPMENT COMPLETED")
