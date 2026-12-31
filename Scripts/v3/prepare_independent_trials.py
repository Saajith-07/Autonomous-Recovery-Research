import json
import hashlib
import itertools

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = Path.cwd()

OUT = ROOT / "Results/v3/independent_protocol"

DATA = (
    ROOT /
    "Datasets/processed/v3/independent_schedules"
)

FREEZE = OUT / "frozen_protocol.json"

N_ROUTES = 56
TICKS = 600
WARMUP = 60

SENSORS = [
    "camera",
    "lidar",
    "radar"
]

MAPS = [
    "Town01",
    "Town02",
    "Town03",
    "Town04",
    "Town05"
]

WEATHERS = [
    "ClearNoon",
    "CloudyNoon",
    "WetNoon",
    "HardRainNoon",
    "WetCloudySunset",
    "HardRainSunset"
]

FAMILIES = [
    "memoryless_dropouts",
    "shared_sensor_bursts",
    "alternating_regimes",
    "recurrent_fault_pulses"
]

POLICIES = [
    "short_history_predictive",
    "proposed_risk_aware",
    "proposed_v3"
]


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


print("=" * 65)
print("FROZEN INDEPENDENT EXPERIMENTAL PROTOCOL")
print("=" * 65)


def verify_existing():

    protocol = json.loads(
        FREEZE.read_text()
    )

    for relative, expected in (
        protocol["protected_hashes"].items()
    ):

        path = ROOT / relative

        assert path.is_file(), str(path)

        assert digest(path) == expected, str(path)

    print("[PASS] All frozen protocol artifacts unchanged")

    return protocol


if FREEZE.exists():

    protocol = verify_existing()

    print(json.dumps(
        protocol["summary"],
        indent=4
    ))

    print("STEP 60 EXISTING FROZEN PROTOCOL VERIFIED")

    raise SystemExit(0)


DATA.mkdir(
    parents=True,
    exist_ok=True
)

policy_config_path = (
    ROOT / "Configs/v3/frozen_recovery_policy.json"
)

policy_config = json.loads(
    policy_config_path.read_text()
)

assert policy_config[
    "improved_policy_selected"
]

assert policy_config[
    "selected_policy"
]["name"] == "fallback_0.2_0.35_10"

print("[PASS] Proposed V3 policy frozen")

research_protocol = json.loads(
    (
        ROOT /
        "Configs/v3/research_protocol.json"
    ).read_text()
)

assert research_protocol[
    "vehicle_evaluation"
]["recommended_independent_routes"] == N_ROUTES

print("[PASS] Recommended statistical sample size preserved")


def make_schedule(family, seed):

    rng = np.random.default_rng(seed)

    schedule = np.zeros(
        (TICKS, 3), dtype=bool
    )

    if family == "memoryless_dropouts":

        active = np.zeros(
            3, dtype=bool
        )

        for t in range(WARMUP, TICKS):

            random_values = rng.random(3)

            active = np.where(
                active,
                random_values >= 0.35,
                random_values < 0.035
            )

            schedule[t] = active

    elif family == "shared_sensor_bursts":

        for t in range(WARMUP, TICKS):

            if rng.random() < 0.035:

                affected = rng.choice(
                    3,
                    size=2,
                    replace=False
                )

                duration = int(
                    min(rng.geometric(0.20), 20)
                )

                schedule[
                    t:min(t + duration, TICKS),
                    affected
                ] = True

            for sensor in range(3):

                if rng.random() < 0.01:

                    schedule[
                        t:min(t + 3, TICKS),
                        sensor
                    ] = True

    elif family == "alternating_regimes":

        active = np.zeros(
            3, dtype=bool
        )

        for t in range(WARMUP, TICKS):

            regime = (
                (t - WARMUP) // 90
            ) % 2

            onset_probability = (
                0.065 if regime == 1
                else 0.012
            )

            recovery_probability = (
                0.22 if regime == 1
                else 0.45
            )

            random_values = rng.random(3)

            active = np.where(
                active,
                random_values >= recovery_probability,
                random_values < onset_probability
            )

            schedule[t] = active

    elif family == "recurrent_fault_pulses":

        for sensor in range(3):

            t = WARMUP + int(
                rng.integers(5, 55)
            )

            while t < TICKS:

                duration = int(
                    rng.integers(3, 10)
                )

                schedule[
                    t:min(t + duration, TICKS),
                    sensor
                ] = True

                t += duration + int(
                    rng.integers(12, 45)
                )

    else:

        raise ValueError(family)

    assert schedule.shape == (TICKS, 3)

    assert not schedule[:WARMUP].any()

    assert schedule.any()

    return schedule


print("\n===== PREPARING INDEPENDENT ROUTE SEEDS =====")

seeds = list(range(301, 301 + N_ROUTES))

previous_seeds = (
    set(range(42, 52)) |
    set(range(101, 111)) |
    set(range(201, 207))
)

assert set(seeds).isdisjoint(previous_seeds)

assert len(set(seeds)) == N_ROUTES

rng = np.random.default_rng(73019)

route_conditions = []

for index, seed in enumerate(seeds):

    route_conditions.append({
        "seed": seed,
        "map": MAPS[index % len(MAPS)],
        "weather": WEATHERS[
            (index + index // 5) % len(WEATHERS)
        ],
        "fault_family": FAMILIES[
            index % len(FAMILIES)
        ]
    })

# Balance execution order across policies.

permutations = list(
    itertools.permutations(POLICIES)
)

orders = [
    permutations[index % 6]
    for index in range(N_ROUTES)
]

rng.shuffle(orders)

print("[PASS] Fresh independent scenario seeds")
print("[PASS] Policy execution order assigned before testing")

print("\n===== GENERATING MATCHED FAULT SCHEDULES =====")

routes = []
trials = []
protected_paths = []

for index, condition in enumerate(
    route_conditions
):

    seed = condition["seed"]

    scenario_id = (
        "v3_" + condition["map"] +
        "_" + str(seed)
    )

    fault_seed = 100000 + seed

    schedule = make_schedule(
        condition["fault_family"],
        fault_seed
    )

    path = DATA / (
        scenario_id + "_faults.csv"
    )

    table = pd.DataFrame(
        schedule.astype(int),
        columns=SENSORS
    )

    table.insert(
        0,
        "step",
        np.arange(TICKS)
    )

    table.to_csv(
        path,
        index=False
    )

    reloaded = pd.read_csv(path)

    np.testing.assert_array_equal(
        reloaded[SENSORS].to_numpy(dtype=bool),
        schedule
    )

    previous = np.vstack([
        np.zeros((1, 3), dtype=bool),
        schedule[:-1]
    ])

    onset = schedule & ~previous

    entry = {
        "scenario_id": scenario_id,
        **condition,
        "fault_seed": fault_seed,
        "control_steps": TICKS,
        "fault_schedule_path":
            str(path.relative_to(ROOT)),
        "fault_schedule_sha256":
            digest(path),
        "injected_sensor_frames":
            int(schedule.sum()),
        "failure_onsets":
            int(onset.sum()),
        "simultaneous_failure_frames":
            int((schedule.sum(axis=1) >= 2).sum())
    }

    routes.append(entry)

    protected_paths.append(path)

    for order, policy in enumerate(
        orders[index],
        1
    ):

        trials.append({
            **entry,
            "execution_order": order,
            "policy": policy,
            "trial_id":
                scenario_id + "_" + policy
        })

    print(
        "[PASS]", scenario_id,
        condition["fault_family"],
        "| Fault sensor-frames:",
        entry["injected_sensor_frames"],
        flush=True
    )

route_manifest = pd.DataFrame(routes)

trial_manifest = pd.DataFrame(trials)

assert len(route_manifest) == 56
assert len(trial_manifest) == 168

assert route_manifest[
    "seed"
].is_unique

assert trial_manifest[
    "trial_id"
].is_unique

assert (
    trial_manifest.groupby(
        "scenario_id"
    ).size() == 3
).all()

assert (
    trial_manifest.groupby(
        "scenario_id"
    )["fault_schedule_sha256"].nunique() == 1
).all()

assert (
    route_manifest.groupby(
        "fault_family"
    ).size() == 14
).all()

route_path = OUT / "route_manifest.csv"

trial_path = OUT / "trial_manifest.csv"

route_manifest.to_csv(
    route_path,
    index=False
)

trial_manifest.to_csv(
    trial_path,
    index=False
)

protected_paths.extend([
    route_path,
    trial_path,
    Path(__file__).resolve(),
    policy_config_path,
    ROOT / "Configs/v3/research_protocol.json",
    ROOT / "Models/v3/calibration/proposed_v1.json",
    ROOT / "Models/proposed/history_aware_recurrence.joblib",
    ROOT / "Models/baseline_prediction/gradient_boosting.joblib",
    ROOT / "Datasets/processed/research_dataset/training_scaler.json",
    ROOT / "Scripts/v3/streaming_recurrence.py",
    ROOT / "Scripts/v3/fallback_aware_supervisor.py",
    ROOT / "Scripts/v3/risk_calibration.py"
])

print("\n===== INDEPENDENT TEST DISTRIBUTION =====")

print(
    route_manifest.groupby(
        ["fault_family", "map"]
    ).size().to_string()
)

print("\n===== POLICY EXECUTION ORDER BALANCE =====")

print(
    pd.crosstab(
        trial_manifest["policy"],
        trial_manifest["execution_order"]
    ).to_string()
)

print("\n===== FREEZING EXPERIMENTAL PROTOCOL =====")

summary = {
    "completed_implementation_step": 60,
    "independent_route_scenarios": N_ROUTES,
    "fault_families": len(FAMILIES),
    "scenarios_per_fault_family": 14,
    "compared_policies": len(POLICIES),
    "planned_live_trials": len(trial_manifest),
    "control_steps_per_trial": TICKS,
    "total_planned_control_steps":
        len(trial_manifest) * TICKS,
    "simulated_duration_hours":
        len(trial_manifest) * TICKS * 0.1 / 3600,
    "fresh_route_seeds": True,
    "matched_fault_schedules": True,
    "policy_execution_order_preassigned": True,
    "model_selection_complete": True,
    "route_geometry_generated": False,
    "live_trials_completed": 0,
    "all_implementation_checks_passed": True
}

protocol = {
    "created_at": datetime.now().isoformat(),
    "summary": summary,
    "policies": POLICIES,
    "selected_v3_policy":
        policy_config["selected_policy"],
    "fault_families": FAMILIES,
    "fault_injection":
        "synthetic_telemetry_dropout",
    "fault_schedule_time_base":
        "zero_based_observation_step",
    "initial_fault_free_frames": WARMUP,
    "simulation_delta_seconds": 0.1,
    "nominal_route_waypoints": 41,
    "nominal_waypoint_spacing_metres": 2.0,
    "route_generation_rule":
        "deterministic map and scenario seed",
    "route_geometry_verification":
        "freeze actual route before paired policies",
    "primary_vehicle_metric":
        "paired_route_progress",
    "primary_prediction_metric":
        "average_precision",
    "bootstrap_replicates": 5000,
    "bootstrap_unit":
        "independent_route_scenario",
    "multiple_comparison_correction": "Holm",
    "technical_failure_rule":
        (
            "Preserve incomplete attempt and retry "
            "the same frozen scenario up to two times; "
            "report unresolved technical failures. "
            "Do not replace scenarios based on results."
        ),
    "behavioral_failure_rule":
        "Retain collisions and incomplete routes",
    "test_based_model_selection": False,
    "protected_hashes": {
        str(path.relative_to(ROOT)): digest(path)
        for path in protected_paths
    }
}

FREEZE.write_text(
    json.dumps(protocol, indent=4)
)

(OUT / "verification.json").write_text(
    json.dumps(summary, indent=4)
)

verify_existing()

print(json.dumps(summary, indent=4))

print("=" * 65)
print("STEP 60 INDEPENDENT PROTOCOL COMPLETED")
print("=" * 65)
