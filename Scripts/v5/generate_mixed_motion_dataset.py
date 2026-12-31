import ast
import sys
import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import observable_faults

RAW = ROOT / "Datasets/raw/v5/mixed_motion_development"

OUT = ROOT / "Datasets/processed/v5/mixed_motion_faults"

RESULTS = ROOT / "Results/v5/mixed_motion_dataset"

COLLECTION = ROOT / "Results/v5/mixed_motion_collection"

SENSORS = ["camera", "lidar", "radar"]

TRAIN_FAMILIES = [
    "renewal_exponential",
    "renewal_lognormal",
    "jittered_periodic",
    "persistent_bursts",
    "shared_shocks",
    "gradual_cycles",
    "dropout_renewal",
    "dropout_bursts"
]

HOLDOUT_FAMILIES = [
    "holdout_weibull",
    "holdout_cross_sensor_cascade"
]

PURE_DROPOUT = {
    "dropout_renewal": "renewal_exponential",
    "dropout_bursts": "persistent_bursts"
}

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


def extract_function(path, name, namespace):

    tree = ast.parse(path.read_text())

    definitions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == name
    ]

    assert len(definitions) == 1, (path, name)

    module = ast.Module(
        body=definitions,
        type_ignores=[]
    )

    ast.fix_missing_locations(module)

    exec(
        compile(module, str(path), "exec"),
        namespace
    )

    return namespace[name]


OUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

assert not (
    RESULTS / "verification.json"
).exists(), "Dataset generation already completed"

print("===== PROTECTED RESEARCH VERIFICATION =====")

protected = load(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen = load(
    ROOT / "Results/v4/independent_protocol/frozen_artifacts.json"
)

verify(protected)
verify(frozen)

print("[PASS]", len(protected), "previous artifacts")
print("[PASS]", len(frozen), "frozen artifacts")

print("===== COLLECTION VERIFICATION =====")

progress = load(COLLECTION / "progress.json")

assert progress["all_collection_completed"]
assert progress["development_only"]
assert progress["completed_parents"] == 20
assert progress["completed_training_parents"] == 12
assert progress["completed_validation_parents"] == 8
assert progress["recorded_control_frames"] == 24000

collection = load(
    COLLECTION / "verified_collection.json"
)

assert len(collection) == 20

print("[PASS] All 20 development parents verified")

print("===== LOADING EXISTING FEATURE CONTRACT =====")

scaler_path = (
    ROOT /
    "Datasets/processed/research_dataset/training_scaler.json"
)

scaler = load(scaler_path)

generator_path = (
    ROOT / "Scripts/v4/generate_diverse_faults.py"
)

worker_path = (
    ROOT / "Scripts/v5/vehicle_recovery_worker.py"
)

namespace = {
    "np": np,
    "hashlib": hashlib,
    "scaler": scaler,
    "SENSORS": SENSORS,
    "observable_faults": observable_faults
}

schedule = extract_function(
    generator_path, "schedule", namespace
)

apply_faults = extract_function(
    generator_path, "apply_faults", namespace
)

labels = extract_function(
    generator_path, "labels", namespace
)

normalize = extract_function(
    worker_path, "normalize", namespace
)

print("[PASS] Existing fault generation functions loaded")
print("[PASS] Exact live-worker normalization loaded")
print("[PASS] Original training-only scaler preserved")

source_paths = [
    scaler_path,
    generator_path,
    worker_path,
    ROOT / "Scripts/recurrence_memory.py",
    ROOT / "Scripts/v5/collect_mixed_motion.py",
    ROOT / "Scripts/v5/run_mixed_motion_collection.py",
    ROOT / "Configs/v5/mixed_motion_development.json",
    COLLECTION / "verified_collection.json",
    COLLECTION / "progress.json"
]

for parent, record in sorted(collection.items()):

    folder = RAW / parent

    telemetry = folder / "sensor_telemetry.csv"

    report = folder / "results.json"

    assert sha(telemetry) == record["telemetry_sha256"]

    assert sha(report) == record["report_sha256"]

    source_paths.extend([telemetry, report])

snapshot = {
    str(path.relative_to(ROOT)): sha(path)
    for path in source_paths
}

(RESULTS / "source_hashes.json").write_text(
    json.dumps(snapshot, indent=2)
)

protocol = {
    "step": "88C",
    "collection_scope": "development_only",
    "training_parents": 12,
    "validation_parents": 8,
    "training_families": TRAIN_FAMILIES,
    "validation_only_families": HOLDOUT_FAMILIES,
    "history_frames": 60,
    "forecast_horizon_frames": 20,
    "minimum_healthy_frames": 5,
    "normalization": "frozen_live_worker",
    "natural_missing_observations_preserved": True,
    "ground_truth_scope": "synthetically_injected_faults",
    "seed_namespace": "v5_mixed_motion_development",
    "previous_independent_tests_used": False
}

(RESULTS / "generation_protocol.json").write_text(
    json.dumps(protocol, indent=2)
)

def normalize_episode(table):

    rows = []

    for row in table.to_dict("records"):

        sensors = {}

        for sensor in SENSORS:

            received = bool(
                row[sensor + "_received"]
            )

            finite = row[sensor + "_finite"]

            quality = row[sensor + "_quality"]

            raw_bytes = row[sensor + "_raw_bytes"]

            sensors[sensor] = {
                "received": received,
                "finite": (
                    bool(finite)
                    if pd.notna(finite)
                    else False
                ),
                "quality": (
                    float(quality)
                    if pd.notna(quality)
                    else None
                ),
                "raw_bytes": (
                    float(raw_bytes)
                    if pd.notna(raw_bytes)
                    else 0.0
                )
            }

        rows.append(
            normalize({
                "speed_kmh": float(row["speed_kmh"]),
                "sensors": sensors
            })
        )

    x = np.asarray(rows, dtype=np.float32)

    assert x.shape == (1200, 3, 5)

    assert np.isfinite(x).all()

    return x


print("===== GENERATING MIXED-MOTION FAULT EPISODES =====")

records = []

motion_records = []

train_parents = set()
validation_parents = set()

used_seeds = set()

for parent, record in sorted(collection.items()):

    split = record["split"]

    seed = int(record["seed"])

    assert split in ["train", "validation"]

    assert 601 <= seed <= 620

    assert split == (
        "train" if seed <= 612 else "validation"
    )

    if split == "train":

        train_parents.add(parent)

    else:

        validation_parents.add(parent)

    table = pd.read_csv(
        RAW / parent / "sensor_telemetry.csv"
    )

    assert len(table) == 1200

    assert table["frame"].is_unique

    assert np.all(
        np.diff(table["step"].to_numpy()) == 1
    )

    speed = table["speed_kmh"].to_numpy()

    assert np.isfinite(speed).all()

    stationary = speed <= 0.5
    moving = speed >= 5.0

    assert stationary.sum() >= 200
    assert moving.sum() >= 200

    original = normalize_episode(table)

    natural_missing = original[:, :, 0] == 0

    families = TRAIN_FAMILIES.copy()

    if split == "validation":

        families += HOLDOUT_FAMILIES

    for family in families:

        name = parent + "__v5mix_" + family

        fault_seed = int.from_bytes(
            hashlib.sha256(
                ("v5_mixed_motion_development:" + name).encode()
            ).digest()[:8],
            "little"
        )

        assert fault_seed not in used_seeds

        used_seeds.add(fault_seed)

        rng = np.random.default_rng(fault_seed)

        severity, mode = schedule(
            len(original),
            PURE_DROPOUT.get(family, family),
            rng
        )

        if family in PURE_DROPOUT:

            active_interval = severity > 0

            severity = active_interval.astype(np.float32)

            mode = active_interval.astype(np.int8)

        x = apply_faults(
            original,
            severity,
            mode
        )

        assert x.shape == original.shape

        assert np.isfinite(x).all()

        assert np.array_equal(
            original[:, :, 4],
            x[:, :, 4]
        )

        assert np.all(
            x[:, :, 0][natural_missing] == 0
        )

        assert np.all(
            x[mode == 1, :4] == 0
        )

        (
            active,
            onset,
            target,
            observable_eligible,
            aligned,
            late
        ) = labels(severity, x)

        assert target.shape == (1200, 3)

        assert np.isin(target, [-1, 0, 1]).all()

        assert not np.any(
            active & (target >= 0)
        )

        assert np.all(target[:59] == -1)
        assert np.all(target[-20:] == -1)

        folder = OUT / split / name

        folder.mkdir(
            parents=True, exist_ok=True
        )

        observation_path = folder / "observations.npz"

        label_path = folder / "labels.npz"

        np.savez_compressed(
            observation_path,
            x=x
        )

        np.savez_compressed(
            label_path,
            severity=severity,
            fault_mode=mode,
            failure_active=active,
            failure_onset=onset,
            recurrence_target=target,
            recovery_eligible=target >= 0,
            observable_eligible=observable_eligible,
            aligned_eligible=aligned,
            natural_missing=natural_missing
        )

        records.append({
            "episode_id": name,
            "parent_episode_id": parent,
            "split": split,
            "scenario": family,
            "dataset": "v5_mixed_motion",
            "map": record["map"],
            "weather": record["weather"],
            "fault_seed": str(fault_seed),
            "observation_path": str(
                observation_path.relative_to(ROOT)
            ),
            "label_path": str(
                label_path.relative_to(ROOT)
            ),
            "eligible_targets": int(
                (target >= 0).sum()
            ),
            "positive_targets": int(
                (target == 1).sum()
            ),
            "observable_aligned_targets": int(
                aligned.sum()
            ),
            "late_age_targets": int(late.sum()),
            "late_age_positive_targets": int(
                (late & (target == 1)).sum()
            ),
            "injected_fault_frames": int(active.sum()),
            "observation_sha256": sha(observation_path),
            "label_sha256": sha(label_path)
        })

        for condition, mask in [
            ("stationary", stationary),
            ("moving", moving),
            ("intermediate", ~(stationary | moving))
        ]:

            selected = target[mask]

            motion_records.append({
                "episode_id": name,
                "parent_episode_id": parent,
                "split": split,
                "scenario": family,
                "motion_condition": condition,
                "targets": int((selected >= 0).sum()),
                "positive_targets": int(
                    (selected == 1).sum()
                )
            })

    print(
        "[PASS]", parent,
        "| Split:", split,
        "| Generated families:", len(families),
        flush=True
    )

manifest = pd.DataFrame(records)

assert len(train_parents) == 12

assert len(validation_parents) == 8

assert train_parents.isdisjoint(validation_parents)

assert manifest["episode_id"].is_unique

assert len(manifest) == 176

assert (
    manifest["split"] == "train"
).sum() == 96

assert (
    manifest["split"] == "validation"
).sum() == 80

assert not (
    (manifest["split"] == "train")
    & manifest["scenario"].isin(HOLDOUT_FAMILIES)
).any()

manifest.to_csv(
    OUT / "dataset_manifest.csv",
    index=False
)

summary = manifest.groupby([
    "split", "scenario"
]).agg(
    episodes=("episode_id", "size"),
    targets=("eligible_targets", "sum"),
    positives=("positive_targets", "sum"),
    aligned_targets=("observable_aligned_targets", "sum"),
    fault_frames=("injected_fault_frames", "sum")
).reset_index()

assert (summary["positives"] > 0).all()

assert (
    summary["targets"] > summary["positives"]
).all()

summary["positive_rate"] = (
    summary["positives"] / summary["targets"]
)

summary.to_csv(
    RESULTS / "fault_family_distribution.csv",
    index=False
)

motion = pd.DataFrame(motion_records)

motion.to_csv(
    RESULTS / "motion_condition_targets.csv",
    index=False
)

motion_summary = motion.groupby([
    "split", "motion_condition"
]).agg(
    targets=("targets", "sum"),
    positives=("positive_targets", "sum")
).reset_index()

motion_summary["positive_rate"] = (
    motion_summary["positives"]
    / motion_summary["targets"]
)

motion_summary.to_csv(
    RESULTS / "motion_condition_summary.csv",
    index=False
)

print("===== FAULT FAMILY DISTRIBUTION =====")

print(summary.round(4).to_string(index=False))

print("===== MOTION CONDITION DISTRIBUTION =====")

print(
    motion_summary.round(4).to_string(index=False)
)

print("===== FINAL DATASET INTEGRITY =====")

for record in manifest.to_dict("records"):

    assert sha(
        ROOT / record["observation_path"]
    ) == record["observation_sha256"]

    assert sha(
        ROOT / record["label_path"]
    ) == record["label_sha256"]

verify(snapshot)
verify(protected)
verify(frozen)

print("[PASS] All source artifacts unchanged")
print("[PASS] All generated dataset checksums verified")

report = {
    "completed_implementation_step": "88C",
    "training_parents": len(train_parents),
    "validation_parents": len(validation_parents),
    "training_derived_episodes": 96,
    "validation_derived_episodes": 80,
    "total_derived_episodes": len(manifest),
    "derived_sensor_frame_observations": (
        len(manifest) * 1200 * 3
    ),
    "training_targets": int(
        manifest.loc[
            manifest["split"] == "train",
            "eligible_targets"
        ].sum()
    ),
    "validation_targets": int(
        manifest.loc[
            manifest["split"] == "validation",
            "eligible_targets"
        ].sum()
    ),
    "training_fault_families": len(TRAIN_FAMILIES),
    "validation_only_fault_families": len(HOLDOUT_FAMILIES),
    "motion_conditions_verified": True,
    "natural_missing_observations_preserved": True,
    "exact_live_worker_normalization": True,
    "original_label_definition_preserved": True,
    "ground_truth_separated_from_observations": True,
    "previous_test_observations_used": False,
    "original_artifacts_unchanged": True,
    "model_retraining_performed": False,
    "all_implementation_checks_passed": True
}

(RESULTS / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("=" * 65)
print("STEP 88C COMPLETED SUCCESSFULLY")
print("=" * 65)
