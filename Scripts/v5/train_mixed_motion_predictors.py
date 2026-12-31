import sys
import json
import hashlib
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path.cwd()

for folder in ["Scripts", "Scripts/v3", "Scripts/v4"]:

    sys.path.insert(0, str(ROOT / folder))

from recurrence_hazard_features import (
    encode_features,
    feature_names
)

OUT = ROOT / "Results/v5/mixed_motion_training"

MODEL_DIR = ROOT / "Models/v5/mixed_motion"

VARIANT = "target_cross"

PARAMETERS = {
    "learning_rate": 0.08,
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 80,
    "l2_regularization": 2.0,
    "early_stopping": False,
    "random_state": 42
}

HOLDOUT = [
    "holdout_weibull",
    "holdout_cross_sensor_cascade"
]

def load(path):

    return json.loads(path.read_text())


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def verify(inventory):

    for path, expected in inventory.items():

        assert sha(ROOT / path) == expected, path


def save_json(path, payload):

    path.write_text(
        json.dumps(payload, indent=4)
    )


OUT.mkdir(parents=True, exist_ok=True)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

assert not (
    OUT / "verification.json"
).exists(), "Training already completed"

started = time.perf_counter()

print("===== PROTECTED ARTIFACT VERIFICATION =====")

protected = load(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen = load(
    ROOT / "Results/v4/independent_protocol/frozen_artifacts.json"
)

mixed_sources = load(
    ROOT / "Results/v5/mixed_motion_dataset/source_hashes.json"
)

verify(protected)
verify(frozen)
verify(mixed_sources)

print("[PASS]", len(protected), "previous artifacts")

print("[PASS]", len(frozen), "frozen artifacts")

dataset_verification = load(
    ROOT / "Results/v5/mixed_motion_dataset/verification.json"
)

assert dataset_verification[
    "all_implementation_checks_passed"
]

assert dataset_verification["training_targets"] == 177153

assert dataset_verification[
    "validation_targets"
] == 147398

print("===== ORIGINAL MODEL CONTRACT =====")

reference_path = (
    ROOT / "Models/v4/selected_predictor.joblib"
)

reference_hash = sha(reference_path)

reference = joblib.load(reference_path)

names = list(feature_names(VARIANT))

assert reference["variant"] == VARIANT

assert list(reference["feature_names"]) == names

assert len(names) == 69

print("[PASS] Frozen V4 feature contract verified")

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

print("===== TRAINING SPLIT VERIFICATION =====")

tables = []

train_parents = set()

validation_parents = set()

for corpus, path in SOURCES.items():

    table = pd.read_csv(path)

    train = table[
        table["split"] == "train"
    ].copy()

    validation = table[
        table["split"] == "validation"
    ]

    train_parents.update(
        train["parent_episode_id"].astype(str)
    )

    validation_parents.update(
        validation["parent_episode_id"].astype(str)
    )

    train["dataset"] = corpus

    train["domain"] = (
        "mixed_motion"
        if corpus == "v5_mixed_motion"
        else "historical"
    )

    assert not train["scenario"].isin(HOLDOUT).any()

    tables.append(train)

manifest = pd.concat(
    tables, ignore_index=True
)

assert train_parents.isdisjoint(validation_parents)

assert len(train_parents) == 24

assert len(validation_parents) == 16

assert manifest["episode_id"].is_unique

assert (manifest["split"] == "train").all()

print("[PASS] Training and validation parents separated")

print("[PASS] Validation observation arrays not loaded")

print("[PASS] Held-out fault families excluded")

print("===== FREEZING TRAINING PROTOCOL =====")

protocol = {
    "step": "88D",
    "feature_variant": VARIANT,
    "feature_count": len(names),
    "model_parameters": PARAMETERS,
    "candidates": {
        "v5_mixed_only": ["mixed_motion"],
        "v5_combined": ["historical", "mixed_motion"]
    },
    "weighting": (
        "Equal domain mass; balanced corpus, "
        "fault family and parent weights"
    ),
    "historical_training_targets": 241396,
    "mixed_motion_training_targets": 177153,
    "expected_combined_targets": 418549,
    "validation_used_for_training": False,
    "independent_tests_used": False,
    "model_selection_performed": False,
    "reference_model_sha256": reference_hash
}

save_json(
    OUT / "training_protocol.json",
    protocol
)

snapshot = {}

for path in list(SOURCES.values()) + [
    reference_path,
    ROOT / "Scripts/v4/recurrence_hazard_features.py",
    ROOT / "Scripts/v5/train_mixed_motion_predictors.py"
]:

    snapshot[
        str(path.relative_to(ROOT))
    ] = sha(path)

print("===== PREPARING TRAINING FEATURES =====")

blocks = []

metadata = []

for i, entry in enumerate(
    manifest.to_dict("records"),
    start=1
):

    observation_path = ROOT / entry["observation_path"]

    label_path = ROOT / entry["label_path"]

    if entry["dataset"] in [
        "v4_diverse", "v5_mixed_motion"
    ]:

        assert sha(observation_path) == (
            entry["observation_sha256"]
        )

        assert sha(label_path) == entry["label_sha256"]

    for path in [observation_path, label_path]:

        snapshot[
            str(path.relative_to(ROOT))
        ] = sha(path)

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

    t, s = np.where(target >= 0)

    if not len(t):

        continue

    y = target[t, s].astype(np.int8)

    assert np.isin(y, [0, 1]).all()

    matrix = encode_features(
        x, t, s, VARIANT
    ).astype(np.float32)

    assert matrix.shape == (len(y), 69)

    assert np.isfinite(matrix).all()

    blocks.append(matrix)

    metadata.append(
        pd.DataFrame({
            "episode_id": entry["episode_id"],
            "parent_episode_id":
                entry["parent_episode_id"],
            "dataset": entry["dataset"],
            "domain": entry["domain"],
            "scenario": entry["scenario"],
            "sensor_index": s,
            "frame": t,
            "target": y
        })
    )

    if i % 20 == 0:

        print(
            "Processed episodes:",
            i, "/", len(manifest),
            flush=True
        )

X = np.concatenate(blocks)

meta = pd.concat(
    metadata, ignore_index=True
)

del blocks
del metadata

assert len(X) == len(meta)

assert len(X) == 418549

assert not meta.duplicated([
    "episode_id", "frame", "sensor_index"
]).any()

counts = meta.groupby("domain").size()

assert counts["historical"] == 241396

assert counts["mixed_motion"] == 177153

save_json(
    OUT / "source_hashes.json",
    snapshot
)

print(counts.to_string())

print("[PASS] All 418,549 training targets verified")

print("===== DOMAIN-BALANCED WEIGHTING =====")

def make_weights(table):

    domains = table["domain"].nunique()

    corpora = table.groupby(
        "domain"
    )["dataset"].transform("nunique")

    families = table.groupby([
        "domain", "dataset"
    ])["scenario"].transform("nunique")

    parents = table.groupby([
        "domain", "dataset", "scenario"
    ])["parent_episode_id"].transform("nunique")

    samples = table.groupby([
        "domain",
        "dataset",
        "scenario",
        "parent_episode_id"
    ])["target"].transform("size")

    weight = 1.0 / (
        domains
        * corpora.to_numpy()
        * families.to_numpy()
        * parents.to_numpy()
        * samples.to_numpy()
    )

    weight *= len(weight) / weight.sum()

    assert np.isfinite(weight).all()

    assert (weight > 0).all()

    return weight


candidates = {
    "v5_mixed_only": ["mixed_motion"],
    "v5_combined": ["historical", "mixed_motion"]
}

records = []

weight_records = []

for name, domains in candidates.items():

    mask = meta["domain"].isin(domains).to_numpy()

    selected = meta.loc[mask].reset_index(drop=True)

    features = X[mask]

    targets = selected["target"].to_numpy()

    weights = make_weights(selected)

    assert len(np.unique(targets)) == 2

    weighted = selected[[
        "domain",
        "dataset",
        "scenario",
        "parent_episode_id"
    ]].copy()

    weighted["weight"] = weights

    summary = weighted.groupby([
        "domain", "dataset"
    ]).agg(
        targets=("weight", "size"),
        total_weight=("weight", "sum")
    ).reset_index()

    summary["candidate"] = name

    weight_records.append(summary)

    domain_mass = weighted.groupby(
        "domain"
    )["weight"].sum()

    assert np.allclose(
        domain_mass.to_numpy(),
        len(targets) / len(domains)
    )

    print(
        "\n===== TRAINING", name, "====="
    )

    print("Targets:", len(targets))

    print("Features:", features.shape[1])

    print(summary.round(4).to_string(index=False))

    begin = time.perf_counter()

    model = HistGradientBoostingClassifier(
        **PARAMETERS
    )

    model.fit(
        features,
        targets,
        sample_weight=weights
    )

    elapsed = time.perf_counter() - begin

    checkpoint = {
        "model": model,
        "variant": VARIANT,
        "feature_names": names,
        "parameters": PARAMETERS,
        "training_domains": domains,
        "training_targets": len(targets),
        "training_prior": float(targets.mean()),
        "selection_split": None,
        "candidate_name": name,
        "calibration": None
    }

    path = MODEL_DIR / (name + ".joblib")

    joblib.dump(checkpoint, path)

    loaded = joblib.load(path)

    assert list(loaded["feature_names"]) == names

    probe = features[
        np.linspace(
            0,
            len(features) - 1,
            200,
            dtype=int
        )
    ]

    expected = model.predict_proba(probe)

    restored = loaded["model"].predict_proba(probe)

    assert np.array_equal(expected, restored)

    assert np.isfinite(restored).all()

    assert np.allclose(restored.sum(axis=1), 1.0)

    record = {
        "candidate": name,
        "training_targets": int(len(targets)),
        "positive_targets": int(targets.sum()),
        "training_parents": int(
            selected["parent_episode_id"].nunique()
        ),
        "feature_count": len(names),
        "training_seconds": elapsed,
        "checkpoint_path": str(path.relative_to(ROOT)),
        "checkpoint_sha256": sha(path),
        "reload_verified": True
    }

    records.append(record)

    print(json.dumps(record, indent=4))

    print("[PASS] Checkpoint reload verified")

    del features
    del selected
    del model
    del loaded
    del weights

pd.DataFrame(records).to_csv(
    OUT / "candidate_training_summary.csv",
    index=False
)

pd.concat(weight_records).to_csv(
    OUT / "training_weight_distribution.csv",
    index=False
)

print("===== FINAL INTEGRITY VERIFICATION =====")

verify(snapshot)
verify(protected)
verify(frozen)
verify(mixed_sources)

assert sha(reference_path) == reference_hash

for record in records:

    assert sha(
        ROOT / record["checkpoint_path"]
    ) == record["checkpoint_sha256"]

print("[PASS] Frozen V4 predictor unchanged")

print("[PASS] Previous source artifacts unchanged")

verification = {
    "completed_implementation_step": "88D",
    "trained_candidates": len(records),
    "feature_count": len(names),
    "historical_training_targets": 241396,
    "mixed_motion_training_targets": 177153,
    "combined_training_targets": 418549,
    "mixed_only_training_parents": 12,
    "combined_training_parents": 24,
    "all_checkpoints_reloaded_successfully": True,
    "validation_observation_arrays_loaded": False,
    "independent_test_loaded": False,
    "model_selection_performed": False,
    "calibration_performed": False,
    "original_v4_model_preserved": True,
    "previous_artifacts_unchanged": True,
    "execution_seconds": time.perf_counter() - started,
    "all_implementation_checks_passed": True
}

save_json(
    OUT / "verification.json",
    verification
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 88D COMPLETED SUCCESSFULLY")
print("=" * 65)
