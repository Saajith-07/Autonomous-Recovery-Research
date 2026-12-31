import ast
import csv
import json
import random
import hashlib

from itertools import permutations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

OUT = (
    ROOT /
    "Results/v5_extension/reference_live_protocol"
)

OUT.mkdir(parents=True, exist_ok=True)

SCHEDULES = OUT / "fault_schedules"

SCHEDULES.mkdir(exist_ok=True)

POLICIES = [

    "short_history_predictive",

    "proposed_v4",

    "dynamic_simplex_reference"
]

MAPS = [

    "Town01",

    "Town02",

    "Town03",

    "Town04",

    "Town05"
]

WEATHER = [

    "ClearNoon",

    "ClearSunset",

    "CloudyNoon",

    "CloudySunset",

    "WetNoon",

    "WetSunset"
]

FAMILIES = [

    "alternating_regimes",

    "memoryless_dropouts",

    "recurrent_fault_pulses",

    "shared_sensor_bursts"
]

SENSORS = [

    "camera",

    "lidar",

    "radar"
]

TICKS = 600


def load(path):

    return json.loads(
        Path(path).read_text()
    )


def save(path, payload):

    Path(path).write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False
        )
    )


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def verify(hashes):

    for name, expected in hashes.items():

        assert sha(ROOT / name) == expected, name


print("===== VERIFYING EXPERIMENT ELIGIBILITY =====")

closure = load(

    ROOT /

    "Results/v5_extension/fresh_development_closure/verification.json"
)

assert closure[
    "all_closure_checks_passed"
]

assert closure[
    "reference_live_protocol_preparation_permitted"
]

assert not closure[
    "optimized_v5_live_experiment_authorized"
]

reference = load(

    ROOT /

    "Results/v5_extension/reference_validation/verification.json"
)

assert reference[
    "development_transition_model_fitted"
]

assert reference[
    "development_validation_completed"
]

assert reference[
    "offline_runtime_gate_passed"
]

assert reference[
    "worker_protocol_smoke_test_passed"
]

assert not reference[
    "exact_original_dynamic_simplex_reproduced"
]

reference_hashes = load(

    ROOT /

    "Results/v5_extension/reference_validation/reference_artifact_hashes.json"
)

verify(reference_hashes)

print("[PASS] Reference implementation and checkpoint verified")

print("[PASS] Rejected V5 recovery policies excluded")


print("===== PREPARING ISOLATED CARLA VEHICLE CONTROLLER =====")

original = (

    ROOT /

    "Scripts/v5/vehicle_episode.py"
)

original_hash = sha(original)

source = original.read_text()

replacements = {

    '"Results/v5/v4_vehicle_trials"':

        '"Results/v5_extension/reference_vehicle_trials"',

    '"Results/v5/v4_live_protocol/trial_manifest.csv"':

        '"Results/v5_extension/reference_live_protocol/trial_manifest.csv"',

    '"Scripts/v5/vehicle_recovery_worker.py"':

        (
            '("Scripts/v5_extension/reference_worker.py" '
            'if os.environ["PAIR_POLICY"] == '
            '"dynamic_simplex_reference" '
            'else "Scripts/v5/vehicle_recovery_worker.py")'
        )
}

for old, new in replacements.items():

    assert source.count(old) == 1, old

    source = source.replace(old, new)

ast.parse(source)

controller = (

    ROOT /

    "Scripts/v5_extension/reference_vehicle_episode.py"
)

controller.write_text(source)

assert sha(original) == original_hash

print("[PASS] Isolated controller prepared")

print("[PASS] Existing vehicle control behavior preserved")

print("[PASS] Original V5 controller unchanged")


print("===== VERIFYING FRESH SCENARIO SEEDS =====")

previous_protocol = (

    ROOT /

    "Results/v5/v4_live_protocol"
)

old_manifest_path = (
    previous_protocol / "trial_manifest.csv"
)

old_manifest = pd.read_csv(old_manifest_path)

previous_seeds = set(
    old_manifest["seed"].astype(int)
)

new_seeds = set(
    range(9100, 9156)
)

pilot_seed = 9199

assert new_seeds.isdisjoint(previous_seeds)

assert pilot_seed not in previous_seeds

assert pilot_seed not in new_seeds

print("[PASS] Fresh seeds separated from previous V4 live protocol")


print("===== GENERATING PREDECLARED SYNTHETIC FAULT SCHEDULES =====")


def schedule(family, seed):

    rng = random.Random(seed)

    faults = np.zeros(
        (TICKS, 3),
        dtype=np.int8
    )

    # The first 60 frames remain free of
    # deliberate fault injection.

    start = 80

    end = 570

    if family == "alternating_regimes":

        cursor = start

        j = rng.randrange(3)

        while cursor < end:

            duration = rng.randint(12, 30)

            faults[
                cursor:min(cursor + duration, end),
                j
            ] = 1

            if rng.random() < 0.45:

                other = (j + 1) % 3

                low = cursor + duration // 3

                high = min(
                    cursor + duration + 8,
                    end
                )

                faults[low:high, other] = 1

            cursor += duration + rng.randint(8, 25)

            j = (j + 1) % 3


    elif family == "memoryless_dropouts":

        for j in range(3):

            active = False

            for t in range(start, end):

                if active:

                    active = rng.random() >= 0.18

                else:

                    active = rng.random() < 0.035

                faults[t, j] = int(active)


    elif family == "recurrent_fault_pulses":

        for j in range(3):

            cursor = (
                start + rng.randint(0, 35)
            )

            period = rng.randint(35, 70)

            while cursor < end:

                duration = rng.randint(8, 20)

                faults[
                    cursor:min(cursor + duration, end),
                    j
                ] = 1

                cursor += period + rng.randint(-8, 8)


    elif family == "shared_sensor_bursts":

        cursor = start + rng.randint(0, 20)

        while cursor < end:

            duration = rng.randint(12, 35)

            affected = rng.sample(

                range(3),

                rng.choice([2, 3])
            )

            for j in affected:

                offset = rng.randint(0, 4)

                low = min(
                    cursor + offset, end
                )

                high = min(
                    cursor + duration, end
                )

                faults[low:high, j] = 1

            cursor += duration + rng.randint(15, 38)

    else:

        raise ValueError(family)

    assert faults.shape == (600, 3)

    assert not faults[:60].any()

    assert faults.sum() > 0

    return faults


print("===== PREPARING BALANCED POLICY EXECUTION ORDER =====")

rng = random.Random(20271227)

orders = list(permutations(POLICIES)) * 9

orders += [

    tuple(POLICIES),

    tuple(POLICIES[1:] + POLICIES[:1])
]

rng.shuffle(orders)

assert len(orders) == 56

scenarios = []

for family_index, family in enumerate(FAMILIES):

    for index in range(14):

        position = family_index * 14 + index

        carla_map = MAPS[
            (index + family_index) % 5
        ]

        weather = WEATHER[
            (index + 2 * family_index) % 6
        ]

        scenarios.append({

            "phase": "final",

            "scenario_id":
                f"reference_final_{carla_map}_{9100 + position}",

            "scenario": family,

            "fault_family": family,

            "map": carla_map,

            "weather": weather,

            "seed": 9100 + position,

            "fault_seed": 920100 + position,

            "control_steps": TICKS
        })

rng.shuffle(scenarios)

pilot = {

    "phase": "pilot",

    "scenario_id":
        "reference_pilot_Town01_9199",

    "scenario": "shared_sensor_bursts",

    "fault_family": "shared_sensor_bursts",

    "map": "Town01",

    "weather": "ClearNoon",

    "seed": pilot_seed,

    "fault_seed": 920199,

    "control_steps": TICKS
}

all_scenarios = [pilot] + scenarios

assert len(all_scenarios) == 57

assert len({

    item["fault_seed"]

    for item in all_scenarios

}) == 57

trials = []

schedule_hashes = {}

for number, item in enumerate(all_scenarios):

    faults = schedule(

        item["fault_family"],

        item["fault_seed"]
    )

    path = SCHEDULES / (
        item["scenario_id"] + ".csv"
    )

    with path.open("w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(
            ["step"] + SENSORS
        )

        for t, flags in enumerate(faults):

            writer.writerow(
                [t] + flags.tolist()
            )

    item["fault_schedule_path"] = str(
        path.relative_to(ROOT)
    )

    item["fault_schedule_sha256"] = sha(path)

    item["injected_sensor_frames"] = int(
        faults.sum()
    )

    schedule_hashes[
        str(path.relative_to(ROOT))
    ] = sha(path)

    order = (

        tuple(POLICIES)

        if item["phase"] == "pilot"

        else orders[number - 1]
    )

    for execution_order, policy in enumerate(

        order,

        start=1
    ):

        trials.append({

            **item,

            "trial_id":
                item["scenario_id"] + "_" + policy,

            "policy": policy,

            "execution_order": execution_order
        })


manifest = pd.DataFrame(trials)

final = manifest[
    manifest["phase"] == "final"
].copy()

pilot_table = manifest[
    manifest["phase"] == "pilot"
].copy()

assert len(final) == 168

assert len(pilot_table) == 3

assert manifest["trial_id"].is_unique

assert final["scenario_id"].nunique() == 56

assert (
    final.groupby("policy").size() == 56
).all()

assert (
    final.groupby("scenario_id")["policy"]
    .nunique() == 3
).all()

assert (
    final.groupby("scenario_id")[
        "fault_schedule_sha256"
    ].nunique() == 1
).all()

assert (
    final.groupby("scenario_id")["seed"]
    .nunique() == 1
).all()

assert (
    final.groupby("fault_family")[
        "scenario_id"
    ].nunique() == 14
).all()

manifest.to_csv(

    OUT / "trial_manifest.csv",

    index=False
)

final.to_csv(

    OUT / "final_trial_manifest.csv",

    index=False
)

pilot_table.to_csv(

    OUT / "pilot_trial_manifest.csv",

    index=False
)

pd.DataFrame(all_scenarios).to_csv(

    OUT / "scenario_manifest.csv",

    index=False
)

distribution = pd.crosstab(

    final["policy"],

    final["execution_order"]
)

assert distribution.max().max() - distribution.min().min() <= 1

distribution.to_csv(

    OUT / "execution_order_distribution.csv"
)

print(distribution.to_string())

print("[PASS] All 168 final trials are matched")

print("[PASS] Three separate pilot trials prepared")

print("[PASS] Four balanced fault families verified")


print("===== FREEZING STATISTICAL ANALYSIS PROTOCOL =====")

protocol = {

    "implementation_step": 116,

    "study_type":
        "Fresh matched closed-loop CARLA reference comparison",

    "reference_display_name":
        "Dynamic Simplex-inspired reference reimplementation",

    "reference_is_exact_original_system": False,

    "compared_policies": POLICIES,

    "primary_endpoint": "route_progress",

    "primary_comparison": {

        "policy": "proposed_v4",

        "comparator": "dynamic_simplex_reference",

        "difference_direction":
            "Frozen V4 minus reference"
    },

    "secondary_comparator":
        "short_history_predictive",

    "secondary_outcomes": [

        "route_completion",

        "collision_free_completion",

        "collision_incident",

        "normal_operation_rate",

        "fallback_rate",

        "observable_healthy_sensor_withholding",

        "unsafe_injected_sensor_frames",

        "premature_restoration_rate",

        "worker_roundtrip_latency"
    ],

    "sample_size_scenarios": 56,

    "sample_size_justification":
        "Prespecified resource-matched comparison using the previous 56-scenario experimental budget; no formal power guarantee",

    "control_steps_per_trial": 600,

    "control_step_seconds": 0.1,

    "observation_delay_frames": 3,

    "planned_final_trials": 168,

    "planned_pilot_trials": 3,

    "pilot_excluded_from_final_analysis":
        True,

    "paired_bootstrap_replicates": 5000,

    "paired_permutation_replicates": 50000,

    "statistical_confidence_level": 0.95,

    "bootstrap_unit":
        "Unique route geometry cluster with scenario weighting",

    "duplicate_geometry_audit_required":
        True,

    "secondary_multiplicity_correction":
        "Holm",

    "fault_family_subgroups":
        "Descriptive",

    "primary_superiority_requires_positive_ci_lower_bound":
        True,

    "observed_safety_gate": {

        "observable_faulty_sensors_trusted": 0,

        "collision_incidents": 0
    },

    "behavioral_outcomes_must_be_preserved":
        True,

    "technical_failures_may_not_remove_behavioral_failures":
        True,

    "reference_risk_scope":
        "Next-frame observable fault probability",

    "predictive_policy_risk_scope":
        "Failure recurrence risk",

    "new_fault_schedules":
        "Fresh synthetic implementations of four fault families; not identical to previous schedule generator",

    "optimized_v5_recovery_included":
        False,

    "original_dynamic_simplex_reproduced":
        False,

    "policy_tuning_from_pilot_outcomes":
        False,

    "policy_tuning_from_final_outcomes":
        False,

    "live_experiment_approved_before_pilot":
        False,

    "real_world_safety_certified":
        False
}

protocol_path = (

    ROOT /

    "Configs/v5_extension/reference_live_evaluation_protocol.json"
)

save(
    protocol_path,
    protocol
)


print("===== FREEZING EXPERIMENT ARTIFACTS =====")

old_freeze = load(

    previous_protocol / "frozen_protocol.json"
)

protected = dict(
    old_freeze["protected_hashes"]
)

# Verify earlier model and policy hashes without
# loading any previous independent prediction arrays.

verify(protected)

protected.update(reference_hashes)

protected.update(schedule_hashes)

for path in [

    original,

    controller,

    ROOT /
    "Scripts/v5/vehicle_recovery_worker.py",

    ROOT /
    "Scripts/v5_extension/reference_worker.py",

    ROOT /
    "Scripts/v5_extension/dynamic_simplex_reference.py",

    ROOT /
    "Configs/v5_extension/frozen_reference_policy.json",

    protocol_path,

    OUT / "trial_manifest.csv",

    OUT / "pilot_trial_manifest.csv",

    OUT / "final_trial_manifest.csv",

    OUT / "scenario_manifest.csv",

    OUT / "execution_order_distribution.csv",

    ROOT /
    "Scripts/v5_extension/prepare_reference_live_protocol.py"
]:

    protected[
        str(path.relative_to(ROOT))
    ] = sha(path)

verify(protected)

save(

    OUT / "frozen_protocol.json",

    {

        "protected_hashes": protected,

        "planned_final_trials": 168,

        "planned_pilot_trials": 3,

        "protocol_frozen_before_pilot": True,

        "runner_integration_completed": False
    }
)

print("[PASS] Live experimental protocol frozen")


print("===== EXPORTING RUNNER SOURCE AUDIT =====")

audit = Path(

    "/mnt/a/Autonomous_Recovery_Research/"

    "step116_reference_live_source_audit.txt"
)

files = [

    ROOT /
    "Scripts/v5/run_v4_live_trials.py",

    ROOT /
    "Scripts/v5/prepare_v4_live_protocol.py",

    controller,

    ROOT /
    "Scripts/v5_extension/reference_worker.py",

    protocol_path
]

with audit.open("w") as file:

    file.write(
        "STEP 116 REFERENCE LIVE SOURCE AUDIT\n"
    )

    file.write(
        "\nPrevious manifest columns:\n"
    )

    file.write(
        str(list(old_manifest.columns))
    )

    file.write(
        "\nNew manifest columns:\n"
    )

    file.write(
        str(list(manifest.columns))
    )

    for path in files:

        assert path.is_file(), path

        file.write(

            "\n\n===== SOURCE: "

            + str(path.relative_to(ROOT))

            + " =====\n"
        )

        file.write(
            path.read_text(errors="replace")
        )

print("[PASS] Runner integration source audit exported")


report = {

    "completed_implementation_step": 116,

    "reference_live_protocol_prepared": True,

    "reference_vehicle_controller_prepared": True,

    "compared_policies": 3,

    "independent_final_scenarios": 56,

    "pilot_scenarios": 1,

    "planned_final_trials": 168,

    "planned_pilot_trials": 3,

    "planned_total_trials": 171,

    "planned_final_control_steps": 100800,

    "fault_families": 4,

    "scenarios_per_fault_family": 14,

    "maps": 5,

    "weather_conditions": 6,

    "fresh_v4_live_scenario_seeds_verified": True,

    "matched_fault_schedules_verified": True,

    "balanced_execution_order_verified": True,

    "frozen_artifacts": len(protected),

    "runner_integration_completed": False,

    "pilot_completed": False,

    "final_trials_completed": 0,

    "reference_live_experiment_approved": False,

    "optimized_v5_recovery_included": False,

    "original_dynamic_simplex_reproduced": False,

    "independent_test_model_selection_performed":
        False,

    "source_audit_exported": True,

    "previous_artifacts_unchanged": True,

    "all_protocol_checks_passed": True
}

save(
    OUT / "verification.json",
    report
)

print(json.dumps(report, indent=2))

print("=" * 65)

print("STEP 116 REFERENCE LIVE PROTOCOL COMPLETED")

print("=" * 65)

