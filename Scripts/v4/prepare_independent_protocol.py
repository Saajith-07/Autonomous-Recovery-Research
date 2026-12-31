import json
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()

OUT = ROOT / "Results/v4/independent_protocol"


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


print("===== VERIFYING DEVELOPMENT GATES =====")

training = json.loads(
    (
        ROOT /
        "Results/v4/training/verification.json"
    ).read_text()
)

recovery = json.loads(
    (
        ROOT /
        "Results/v4/recovery/verification.json"
    ).read_text()
)

assert training["development_gate_passed"]

assert recovery[
    "development_recovery_gate_passed"
]

model = ROOT / "Models/v4/selected_predictor.joblib"

configuration = json.loads(
    (
        ROOT /
        "Configs/v4/frozen_recovery_policy.json"
    ).read_text()
)

assert sha256(model) == training["model_sha256"]

assert sha256(model) == configuration[
    "predictor_sha256"
]

assert sha256(
    ROOT / configuration["calibrator"]
) == configuration["calibrator_sha256"]

print("[PASS] Development improvement gates satisfied")
print("[PASS] V4 predictor and calibration verified")

print("===== FREEZING MODELS AND CONFIGURATIONS =====")

protected = {}

for folder in [
    ROOT / "Models",
    ROOT / "Configs/v4"
]:

    for path in sorted(folder.rglob("*")):

        if not path.is_file():
            continue

        if path.name == "final_prediction_protocol.json":
            continue

        if "__pycache__" in path.parts:
            continue

        if path.suffix == ".pyc":
            continue

        protected[
            path.relative_to(ROOT).as_posix()
        ] = sha256(path)

for relative in [
    "Scripts/recurrence_memory.py",
    "Scripts/v3/risk_calibration.py",
    "Scripts/v4/recurrence_hazard_features.py"
]:

    protected[relative] = sha256(
        ROOT / relative
    )

snapshot = OUT / "frozen_artifacts.json"

if snapshot.exists():

    assert json.loads(
        snapshot.read_text()
    ) == protected

else:

    snapshot.write_text(
        json.dumps(protected, indent=4)
    )

print(
    "[PASS]",
    len(protected),
    "frozen model and configuration artifacts"
)

print("===== FRESH DRIVING SCENARIOS =====")

MAPS = [
    "Town01",
    "Town02",
    "Town03",
    "Town04",
    "Town05"
]

WEATHER = [
    "ClearNoon",
    "WetNoon",
    "CloudyNoon",
    "ClearSunset",
    "WetSunset",
    "CloudySunset"
]

FAMILIES = [
    "geometric_dropout",
    "loglogistic_renewal",
    "refractory_hazard_ramp",
    "asynchronous_common_shocks"
]

parents = []

schedules = []

for index in range(30):

    seed = 401 + index

    town = MAPS[index % len(MAPS)]

    weather = WEATHER[index % len(WEATHER)]

    parent = f"v4_{town}_{seed}"

    parents.append({
        "parent_episode_id": parent,
        "map": town,
        "weather": weather,
        "seed": seed,
        "frames": 1200
    })

    for family in FAMILIES:

        name = (
            parent + "__" + family
        )

        fault_seed = int.from_bytes(
            hashlib.sha256(
                name.encode()
            ).digest()[:8],
            "little"
        )

        schedules.append({
            "episode_id": name,
            "parent_episode_id": parent,
            "fault_family": family,
            "fault_seed": str(fault_seed),
            "frames": 1200
        })

parents = pd.DataFrame(parents)

schedules = pd.DataFrame(schedules)

assert len(parents) == 30

assert parents[
    "parent_episode_id"
].is_unique

assert len(schedules) == 120

assert schedules["episode_id"].is_unique

assert schedules["fault_seed"].is_unique

for filename, frame in [
    ("parent_episode_manifest.csv", parents),
    ("fault_schedule_manifest.csv", schedules)
]:

    path = OUT / filename

    content = frame.to_csv(index=False)

    if path.exists():

        assert path.read_text() == content

    else:

        path.write_text(content)

print(
    parents.groupby([
        "map", "weather"
    ]).size().to_string()
)

print("[PASS] 30 fresh parent scenario identifiers")
print("[PASS] 120 unique fault schedule seeds")


print("===== INDEPENDENT EVALUATION PROTOCOL =====")

protocol = {
    "phase": 4,

    "completed_development_step": 71,

    "selected_predictor":
        training["selected_candidate"],

    "parent_episodes": 30,

    "frames_per_parent": 1200,

    "fault_families": FAMILIES,

    "derived_fault_episodes": 120,

    "target_horizon_frames": 20,

    "primary_metric": "average_precision",

    "secondary_metrics": [
        "ROC-AUC",
        "F1",
        "Brier score",
        "Calibration error",
        "Inference latency",
        "Unsafe trusted sensor frames",
        "Healthy sensor withholding",
        "Premature restoration rate"
    ],

    "primary_baseline":
        "short_history",

    "comparison_scope": (
        "Compare frozen models on matched targets "
        "from fresh common telemetry trajectories"
    ),

    "statistical_unit":
        "Independent parent episode",

    "bootstrap_replicates": 5000,

    "model_retraining_after_test": False,

    "test_based_threshold_selection": False,

    "failure_schedules_preassigned": True,

    "fault_generator_code_frozen": False,

    "route_geometry_generated": False,

    "raw_data_collected": False,

    "qualification": (
        "Fresh synthetic fault processes do not "
        "constitute physical sensor failure evidence"
    )
}

path = (
    ROOT /
    "Configs/v4/final_prediction_protocol.json"
)

if path.exists():

    assert json.loads(
        path.read_text()
    ) == protocol

else:

    path.write_text(
        json.dumps(protocol, indent=4)
    )

print("===== COLLECTOR SOURCE AUDIT =====")

audit_path = Path(
    "/mnt/a/Autonomous_Recovery_Research/"
    "step72_independent_collection_audit.txt"
)

files = [
    ROOT / "Scripts/collect_moving_pilot.py",

    ROOT / "Scripts/collect_final_episode.py",

    ROOT / "Scripts/final_independent_evaluation.py",

    ROOT / "Scripts/v3/vehicle_episode.py",

    ROOT / "Scripts/v3/statistical_analysis.py",

    ROOT / "tools/activate_carla.sh"
]

with audit_path.open(
    "w",
    encoding="utf-8"
) as file:

    file.write(
        json.dumps(protocol, indent=4)
    )

    file.write(
        "\n===== AVAILABLE COLLECTION SCRIPTS =====\n"
    )

    for path in sorted(
        (ROOT / "Scripts").glob("*.py")
    ):

        if any(
            word in path.name
            for word in [
                "collect", "independent", "episode"
            ]
        ):

            file.write(
                str(path.relative_to(ROOT)) + "\n"
            )

    for path in files:

        if path.is_file():

            file.write(
                "\n===== "
                + str(path.relative_to(ROOT))
                + " =====\n"
            )

            file.write(
                path.read_text()
            )

report = {
    "implementation_step": 72,

    "protocol_preparation_completed": True,

    "planned_independent_parents": 30,

    "planned_fault_episodes": 120,

    "planned_raw_control_frames": 36000,

    "planned_derived_sensor_observations": 432000,

    "frozen_artifact_count": len(protected),

    "previous_tests_loaded": False,

    "new_data_collected": False,

    "all_protocol_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("===== UPLOAD SOURCE AUDIT =====")

print(audit_path)

print("STEP 72 PROTOCOL PREPARATION COMPLETED")
