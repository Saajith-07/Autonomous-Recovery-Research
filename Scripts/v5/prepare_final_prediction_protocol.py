import ast
import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

OUT = ROOT / "Results/v5/independent_prediction_protocol"

SCHEDULES = (
    ROOT /
    "Datasets/processed/v5/independent_fault_schedules"
)

N = 1200

FAMILIES = [
    "geometric_dropout",
    "loglogistic_renewal",
    "refractory_hazard_ramp",
    "asynchronous_common_shocks"
]

WEATHERS = [
    "ClearNoon",
    "ClearSunset",
    "CloudyNoon",
    "CloudySunset",
    "WetNoon",
    "WetSunset"
]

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


OUT.mkdir(parents=True, exist_ok=True)

SCHEDULES.mkdir(parents=True, exist_ok=True)

assert not (
    OUT / "verification.json"
).exists(), "Independent protocol already frozen"

print("===== PROTECTED RESEARCH VERIFICATION =====")

protected = load(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen_v4 = load(
    ROOT / "Results/v4/independent_protocol/frozen_artifacts.json"
)

v5_sources = load(
    ROOT / "Results/v5/mixed_motion_evaluation/source_hashes.json"
)

recovery_sources = load(
    ROOT / "Results/v5/mixed_motion_recovery/source_hashes.json"
)

verify(protected)
verify(frozen_v4)
verify(v5_sources)
verify(recovery_sources)

print("[PASS] Previous research artifacts preserved")

print("===== SELECTED V5 PREDICTOR VERIFICATION =====")

selection = load(
    ROOT /
    "Results/v5/mixed_motion_evaluation/selected_candidate.json"
)

assert selection["development_gate_passed"]

assert selection["selected_candidate"] == "v5_combined"

v5_model = ROOT / selection["candidate_checkpoint"]

assert sha(v5_model) == selection["candidate_sha256"]

v5_calibration = ROOT / selection["calibration_path"]

calibration = load(v5_calibration)

assert calibration["model_sha256"] == sha(v5_model)

recovery = load(
    ROOT /
    "Results/v5/mixed_motion_recovery/verification.json"
)

assert not recovery["development_gate_passed"]

assert recovery["selected_policy"] == "frozen_v4"

print("[PASS] V5 prediction model verified")

print("[PASS] Unsuccessful V5 recovery configurations excluded")

print("===== PREPARING FRESH INDEPENDENT SCENARIOS =====")

parents = []

for index in range(30):

    seed = 701 + index

    map_name = f"Town{index % 5 + 1:02d}"

    weather = WEATHERS[index // 5]

    parent = f"v5final_{map_name}_{seed}"

    parents.append({
        "parent_episode_id": parent,
        "seed": seed,
        "map": map_name,
        "weather": weather,
        "frames": N,
        "motion_protocol": "mixed_motion",
        "split": "final_independent"
    })

parents = pd.DataFrame(parents)

assert len(parents) == 30

assert parents["parent_episode_id"].is_unique

assert parents["seed"].is_unique

assert parents.groupby([
    "map", "weather"
]).size().eq(1).all()

parents.to_csv(
    OUT / "parent_manifest.csv",
    index=False
)

print(
    parents.groupby([
        "map", "weather"
    ]).size().to_string()
)

print("[PASS] 30 fresh scenario identifiers")

print("===== LOADING EXISTING INDEPENDENT FAULT GENERATOR =====")

generator_path = (
    ROOT / "Scripts/v4/final_fault_schedules.py"
)

tree = ast.parse(
    generator_path.read_text()
)

definitions = [
    node for node in tree.body

    if isinstance(node, ast.FunctionDef)
    and node.name == "generate"
]

assert len(definitions) == 1

module = ast.Module(
    body=definitions,
    type_ignores=[]
)

ast.fix_missing_locations(module)

namespace = {
    "np": np,
    "N": N
}

exec(
    compile(
        module,
        str(generator_path),
        "exec"
    ),
    namespace
)

generate = namespace["generate"]

print("[PASS] Existing generator loaded without executing its main routine")

print("===== FREEZING NEW FAULT SCHEDULES =====")

schedules = []

for parent in parents.to_dict("records"):

    for index, family in enumerate(FAMILIES):

        seed = (
            100000
            + int(parent["seed"]) * 10
            + index
        )

        severity, mode, active, onset = generate(
            family,
            seed
        )

        assert severity.shape == (N, 3)

        assert mode.shape == (N, 3)

        assert active.shape == (N, 3)

        assert onset.shape == (N, 3)

        assert np.isfinite(severity).all()

        assert np.array_equal(
            active, severity >= 0.5
        )

        expected_onset = active & ~np.vstack([
            np.zeros((1, 3), dtype=bool),
            active[:-1]
        ])

        assert np.array_equal(
            onset,
            expected_onset
        )

        assert active.any()

        episode = (
            parent["parent_episode_id"]
            + "__"
            + family
        )

        path = SCHEDULES / (episode + ".npz")

        np.savez_compressed(
            path,
            severity=severity,
            fault_mode=mode,
            failure_active=active,
            failure_onset=onset
        )

        schedules.append({
            "episode_id": episode,
            "parent_episode_id":
                parent["parent_episode_id"],
            "map": parent["map"],
            "weather": parent["weather"],
            "parent_seed": int(parent["seed"]),
            "fault_family": family,
            "fault_seed": seed,
            "frames": N,
            "injected_fault_frames": int(active.sum()),
            "schedule_path": str(
                path.relative_to(ROOT)
            ),
            "schedule_sha256": sha(path)
        })

manifest = pd.DataFrame(schedules)

assert len(manifest) == 120

assert manifest["episode_id"].is_unique

assert manifest["fault_seed"].is_unique

assert manifest.groupby(
    "parent_episode_id"
).size().eq(4).all()

assert manifest.groupby(
    "fault_family"
).size().eq(30).all()

manifest.to_csv(
    OUT / "fault_schedule_manifest.csv",
    index=False
)

print(
    manifest.groupby("fault_family").agg(
        episodes=("episode_id", "size"),
        fault_frames=("injected_fault_frames", "sum")
    ).to_string()
)

print("===== FREEZING EVALUATION PROTOCOL =====")

protocol = {
    "step": "89A",
    "primary_predictor": "v5_combined",
    "primary_comparator": "frozen_v4",
    "secondary_comparator": "short_history",
    "primary_metric": "average_precision",
    "primary_prediction_scope": "raw_probability",
    "secondary_metrics": [
        "roc_auc",
        "brier_score",
        "calibration_error",
        "observable_aligned_average_precision",
        "fault_family_average_precision"
    ],
    "independent_parents": 30,
    "frames_per_parent": N,
    "motion_protocol": "mixed_motion",
    "fault_families": FAMILIES,
    "fault_episodes": 120,
    "history_frames": 60,
    "forecast_horizon_frames": 20,
    "minimum_healthy_frames": 5,
    "bootstrap_unit": "independent_parent_episode",
    "bootstrap_replicates": 5000,
    "confidence_level": 0.95,
    "bootstrap_seed": 2027,
    "primary_superiority_criterion": (
        "Lower paired 95 percent bootstrap "
        "confidence bound for V5 minus V4 AP "
        "must exceed zero"
    ),
    "sample_size_basis": (
        "Matched practical design with prior "
        "30-parent experiment; not a formal AP power calculation"
    ),
    "fault_mechanisms_previously_studied": True,
    "new_fault_realizations": True,
    "predictor_retraining_after_test": False,
    "threshold_selection_after_test": False,
    "v5_recovery_development_gate_passed": False,
    "v5_live_recovery_approved": False,
    "real_world_safety_certified": False
}

protocol_path = (
    ROOT / "Configs/v5/final_prediction_protocol.json"
)

assert not protocol_path.exists()

save(protocol_path, protocol)

paths = [
    protocol_path,
    v5_model,
    v5_calibration,
    ROOT / "Models/v4/selected_predictor.joblib",
    ROOT / "Models/v4/calibration.json",
    ROOT / "Models/baseline_prediction/gradient_boosting.joblib",
    ROOT / "Scripts/recurrence_memory.py",
    ROOT / "Scripts/v4/recurrence_hazard_features.py",
    ROOT / "Scripts/v5/collect_mixed_motion.py",
    ROOT / "Scripts/v5/vehicle_recovery_worker.py",
    ROOT / "Datasets/processed/research_dataset/training_scaler.json",
    ROOT / "Scripts/v5/prepare_final_prediction_protocol.py",
    ROOT / "Results/v5/mixed_motion_evaluation/selected_candidate.json",
    ROOT / "Results/v5/mixed_motion_evaluation/verification.json",
    ROOT / "Results/v5/mixed_motion_recovery/verification.json",
    generator_path,
    OUT / "parent_manifest.csv",
    OUT / "fault_schedule_manifest.csv"
]

paths.extend(
    ROOT / path
    for path in manifest["schedule_path"]
)

inventory = {
    str(path.relative_to(ROOT)): sha(path)
    for path in paths
}

save(
    OUT / "frozen_artifacts.json",
    inventory
)

verify(inventory)

verify(protected)

verify(frozen_v4)

verify(v5_sources)

verify(recovery_sources)

report = {
    "completed_implementation_step": "89A",
    "selected_predictor": "v5_combined",
    "planned_independent_parents": 30,
    "planned_fault_episodes": 120,
    "planned_control_frames": 36000,
    "planned_derived_sensor_observations": 432000,
    "frozen_artifacts": len(inventory),
    "primary_comparator": "frozen_v4",
    "bootstrap_replicates": 5000,
    "fault_schedules_frozen": True,
    "fresh_scenario_seeds": True,
    "model_selection_completed": True,
    "previous_artifacts_unchanged": True,
    "new_independent_observations_collected": False,
    "independent_evaluation_completed": False,
    "recovery_availability_resolved": False,
    "all_protocol_checks_passed": True
}

save(
    OUT / "verification.json",
    report
)

print(json.dumps(report, indent=4))

print("=" * 65)
print("STEP 89A COMPLETED SUCCESSFULLY")
print("=" * 65)
