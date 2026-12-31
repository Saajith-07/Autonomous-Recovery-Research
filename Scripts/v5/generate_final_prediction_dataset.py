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

PROTOCOL = ROOT / "Results/v5/independent_prediction_protocol"

COLLECTION = ROOT / "Results/v5/independent_prediction_collection"

RAW = ROOT / "Datasets/raw/v5/final_independent_prediction"

OUT = ROOT / "Datasets/processed/v5/final_independent_prediction"

RESULTS = ROOT / "Results/v5/independent_prediction_dataset"

SENSORS = ["camera", "lidar", "radar"]

def load(path):

    return json.loads(path.read_text())


def save(path, payload):

    path.write_text(
        json.dumps(payload, indent=4)
    )


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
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

    assert len(definitions) == 1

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
).exists(), "Independent dataset already generated"

print("===== ORIGINAL RESEARCH AND PROTOCOL VERIFICATION =====")

protected = load(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen = load(
    PROTOCOL / "frozen_artifacts.json"
)

implementation = load(
    COLLECTION / "amended_collection_implementation.json"
)

verify(protected)
verify(frozen)
verify(implementation)

print("[PASS] Original research artifacts preserved")

print("[PASS] Frozen independent protocol unchanged")

print("[PASS] Collection implementation unchanged")

print("===== INDEPENDENT COLLECTION VERIFICATION =====")

progress = load(
    COLLECTION / "verification.json"
)

assert progress["all_collection_completed"]

assert progress["completed_parents"] == 30

assert progress["recorded_control_frames"] == 36000

assert progress["motion_qualified_parents"] == 29

assert progress["motion_coverage_failed_parents"] == 1

collection = load(
    COLLECTION / "verified_collection.json"
)

assert len(collection) == 30

parents = pd.read_csv(
    PROTOCOL / "parent_manifest.csv"
)

schedules = pd.read_csv(
    PROTOCOL / "fault_schedule_manifest.csv"
)

assert len(parents) == 30

assert len(schedules) == 120

assert parents["parent_episode_id"].is_unique

assert schedules["episode_id"].is_unique

assert set(collection) == set(
    parents["parent_episode_id"]
)

assert set(
    schedules["parent_episode_id"]
) == set(collection)

assert schedules.groupby(
    "parent_episode_id"
).size().eq(4).all()

assert schedules.groupby(
    "fault_family"
).size().eq(30).all()

amendment_path = (
    COLLECTION / "motion_coverage_amendment.json"
)

amendment = load(amendment_path)

assert not amendment["prediction_results_used_for_amendment"]

assert amendment["original_failed_attempts_preserved"]

print("[PASS] All 30 independent parents matched")

print("[PASS] All 120 preassigned schedules matched")

print("===== LOADING FROZEN NORMALIZATION AND LABEL CONTRACT =====")

scaler_path = (
    ROOT /
    "Datasets/processed/research_dataset/training_scaler.json"
)

scaler = load(scaler_path)

worker_path = (
    ROOT / "Scripts/v5/vehicle_recovery_worker.py"
)

generator_path = (
    ROOT / "Scripts/v4/generate_diverse_faults.py"
)

development_generator = (
    ROOT / "Scripts/v5/generate_mixed_motion_dataset.py"
)

namespace = {
    "np": np,
    "pd": pd,
    "SENSORS": SENSORS,
    "scaler": scaler,
    "observable_faults": observable_faults
}

normalize = extract_function(
    worker_path, "normalize", namespace
)

normalize_episode = extract_function(
    development_generator,
    "normalize_episode",
    namespace
)

apply_faults = extract_function(
    generator_path,
    "apply_faults",
    namespace
)

labels = extract_function(
    generator_path,
    "labels",
    namespace
)

print("[PASS] Same live-worker normalization as V5 development")

print("[PASS] Original recurrence label definition preserved")

snapshot = {}

paths = [
    scaler_path,
    worker_path,
    generator_path,
    development_generator,
    amendment_path,
    COLLECTION / "verification.json",
    COLLECTION / "verified_collection.json",
    PROTOCOL / "parent_manifest.csv",
    PROTOCOL / "fault_schedule_manifest.csv",
    ROOT / "Scripts/v5/generate_final_prediction_dataset.py"
]

for path in paths:

    snapshot[
        str(path.relative_to(ROOT))
    ] = sha(path)

print("===== PREPARING INDEPENDENT PARENT TELEMETRY =====")

prepared = {}

parent_records = []

for parent, record in sorted(collection.items()):

    assert record["split"] == "final_independent"

    folder = RAW / parent

    telemetry_path = folder / "sensor_telemetry.csv"

    report_path = folder / "results.json"

    assert sha(
        telemetry_path
    ) == record["telemetry_sha256"]

    assert sha(
        report_path
    ) == record["report_sha256"]

    for path in [
        telemetry_path, report_path
    ]:

        snapshot[
            str(path.relative_to(ROOT))
        ] = sha(path)

    table = pd.read_csv(telemetry_path)

    assert len(table) == 1200

    assert table["frame"].is_unique

    assert np.all(
        np.diff(table["step"].to_numpy()) == 1
    )

    assert table["episode_id"].eq(parent).all()

    speed = table["speed_kmh"].to_numpy()

    assert np.isfinite(speed).all()

    stationary = speed <= 0.5

    moving = speed >= 5.0

    intermediate = ~(stationary | moving)

    assert stationary.sum() == record["stationary_frames"]

    assert moving.sum() == record["moving_frames"]

    qualified = bool(
        stationary.sum() >= 200
        and moving.sum() >= 200
    )

    original = normalize_episode(table)

    assert original.shape == (1200, 3, 5)

    motion = np.full(
        1200, 2, dtype=np.int8
    )

    motion[stationary] = 0

    motion[moving] = 1

    prepared[parent] = {
        "x": original,
        "natural_missing": original[:, :, 0] == 0,
        "motion": motion,
        "qualified": qualified
    }

    parent_records.append({
        "parent_episode_id": parent,
        "map": record["map"],
        "weather": record["weather"],
        "seed": record["seed"],
        "motion_qualified": qualified,
        "stationary_frames": int(stationary.sum()),
        "moving_frames": int(moving.sum()),
        "intermediate_frames": int(intermediate.sum()),
        "collision_callbacks": record["collision_count"],
        "synchronization_rate": record["synchronization_rate"]
    })

parent_summary = pd.DataFrame(parent_records)

assert len(parent_summary) == 30

assert parent_summary["motion_qualified"].sum() == 29

parent_summary.to_csv(
    RESULTS / "parent_motion_coverage.csv",
    index=False
)

print("[PASS] 30 technically complete parent recordings")

print("[PASS] 29 motion-qualified parents")

print("[PASS] Motion coverage exception preserved")

print("===== APPLYING FROZEN INDEPENDENT FAULT SCHEDULES =====")

records = []

for number, entry in enumerate(
    schedules.to_dict("records"),
    start=1
):

    parent = entry["parent_episode_id"]

    episode = entry["episode_id"]

    schedule_path = ROOT / entry["schedule_path"]

    assert sha(
        schedule_path
    ) == entry["schedule_sha256"]

    snapshot[
        str(schedule_path.relative_to(ROOT))
    ] = sha(schedule_path)

    with np.load(
        schedule_path,
        allow_pickle=False
    ) as file:

        severity = file["severity"]

        mode = file["fault_mode"]

        expected_active = file["failure_active"]

        expected_onset = file["failure_onset"]

    original = prepared[parent]["x"]

    natural_missing = prepared[parent]["natural_missing"]

    x = apply_faults(
        original,
        severity,
        mode
    )

    assert x.shape == (1200, 3, 5)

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

    assert np.array_equal(active, expected_active)

    assert np.array_equal(onset, expected_onset)

    assert np.isin(target, [-1, 0, 1]).all()

    assert np.all(target[:59] == -1)

    assert np.all(target[-20:] == -1)

    assert not np.any(
        active & (target >= 0)
    )

    folder = OUT / episode

    folder.mkdir(parents=True, exist_ok=True)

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
        natural_missing=natural_missing,
        motion_condition=prepared[parent]["motion"]
    )

    records.append({
        "episode_id": episode,
        "parent_episode_id": parent,
        "split": "final_independent",
        "map": entry["map"],
        "weather": entry["weather"],
        "scenario": entry["fault_family"],
        "fault_seed": int(entry["fault_seed"]),
        "motion_qualified": prepared[parent]["qualified"],
        "observation_path": str(
            observation_path.relative_to(ROOT)
        ),
        "label_path": str(
            label_path.relative_to(ROOT)
        ),
        "observation_sha256": sha(observation_path),
        "label_sha256": sha(label_path),
        "schedule_sha256": entry["schedule_sha256"],
        "eligible_targets": int((target >= 0).sum()),
        "positive_targets": int((target == 1).sum()),
        "observable_aligned_targets": int(aligned.sum()),
        "aligned_positive_targets": int(
            (aligned & (target == 1)).sum()
        ),
        "late_age_targets": int(late.sum()),
        "injected_fault_frames": int(active.sum())
    })

    if number % 10 == 0:

        print(
            "Generated:",
            number, "/120",
            flush=True
        )

manifest = pd.DataFrame(records)

assert len(manifest) == 120

assert manifest["episode_id"].is_unique

assert manifest["parent_episode_id"].nunique() == 30

assert manifest["motion_qualified"].sum() == 116

assert manifest.groupby(
    "parent_episode_id"
).size().eq(4).all()

manifest_path = OUT / "dataset_manifest.csv"

manifest.to_csv(
    manifest_path,
    index=False
)

summary = manifest.groupby("scenario").agg(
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

print("===== INDEPENDENT DATASET DISTRIBUTION =====")

print(summary.round(5).to_string(index=False))

print("===== FREEZING GENERATED OBSERVATIONS AND LABELS =====")

generated = {
    str(manifest_path.relative_to(ROOT)): sha(manifest_path)
}

for entry in records:

    generated[
        entry["observation_path"]
    ] = entry["observation_sha256"]

    generated[
        entry["label_path"]
    ] = entry["label_sha256"]

verify(snapshot)
verify(generated)
verify(protected)
verify(frozen)
verify(implementation)

save(
    RESULTS / "source_hashes.json",
    snapshot
)

save(
    RESULTS / "generated_artifact_hashes.json",
    generated
)

report = {
    "completed_implementation_step": "89C",
    "independent_parent_episodes": 30,
    "motion_qualified_parents": 29,
    "derived_fault_episodes": len(manifest),
    "motion_qualified_fault_episodes": 116,
    "derived_sensor_frame_observations": (
        len(manifest) * 1200 * 3
    ),
    "matched_prediction_targets": int(
        manifest["eligible_targets"].sum()
    ),
    "positive_prediction_targets": int(
        manifest["positive_targets"].sum()
    ),
    "observable_aligned_targets": int(
        manifest["observable_aligned_targets"].sum()
    ),
    "frozen_fault_schedules_preserved": True,
    "natural_missing_observations_preserved": True,
    "original_label_definition_preserved": True,
    "live_worker_normalization_preserved": True,
    "motion_coverage_exception_preserved": True,
    "generated_dataset_frozen": True,
    "model_retraining_performed": False,
    "model_selection_performed": False,
    "prediction_evaluation_performed": False,
    "original_artifacts_unchanged": True,
    "all_implementation_checks_passed": True
}

save(
    RESULTS / "verification.json",
    report
)

print(json.dumps(report, indent=4))

print("=" * 65)
print("STEP 89C COMPLETED SUCCESSFULLY")
print("=" * 65)
