import ast
import hashlib
import itertools
import json

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

OUT = ROOT / "Results/v5/v4_live_protocol"

DATA = (
    ROOT / "Datasets/processed/v5/v4_live_schedules"
)

FREEZE = OUT / "frozen_protocol.json"

N_ROUTES = 56
TICKS = 600
WARMUP = 60

SENSORS = ["camera", "lidar", "radar"]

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
    "proposed_v3",
    "proposed_v4"
]


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_json(path):

    return json.loads(path.read_text())


def verify_hashes(records):

    for relative, expected in records.items():

        path = ROOT / relative

        assert path.is_file(), path
        assert digest(path) == expected, path


print("=" * 65)
print("V4 INDEPENDENT CLOSED-LOOP PROTOCOL")
print("=" * 65)


if FREEZE.exists():

    protocol = load_json(FREEZE)

    verify_hashes(protocol["protected_hashes"])

    print("[PASS] Existing frozen protocol unchanged")

    print(json.dumps(
        protocol["summary"],
        indent=4
    ))

    print("STEP 81 EXISTING PROTOCOL VERIFIED")

    raise SystemExit(0)


print("\n===== PROTECTED RESEARCH VERIFICATION =====")

for relative in [
    "Results/v4/protocol/protected_artifacts.json",
    "Results/v4/independent_protocol/frozen_artifacts.json",
    "Results/v5/live_integration/implementation_hashes.json"
]:

    records = load_json(ROOT / relative)

    verify_hashes(records)

    print(
        "[PASS]",
        len(records),
        "verified artifacts"
    )


integration = load_json(
    ROOT / "Results/v5/live_integration/verification.json"
)

assert integration[
    "all_implementation_checks_passed"
]

assert integration[
    "maximum_probability_difference"
] == 0


print("\n===== REUSING VERIFIED FAULT GENERATOR =====")

source_path = (
    ROOT / "Scripts/v3/prepare_independent_trials.py"
)

tree = ast.parse(
    source_path.read_text()
)

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "make_schedule"
]

assert len(functions) == 1

module = ast.Module(
    body=functions,
    type_ignores=[]
)

namespace = {
    "np": np,
    "TICKS": TICKS,
    "WARMUP": WARMUP
}

exec(
    compile(
        ast.fix_missing_locations(module),
        str(source_path),
        "exec"
    ),
    namespace
)

make_schedule = namespace["make_schedule"]

print("[PASS] Original V3 fault generator reused")
print("[PASS] Original protocol not executed or modified")


print("\n===== INDEPENDENT SEED SEPARATION =====")

previous_seeds = (
    set(range(42, 52))
    | set(range(101, 111))
    | set(range(201, 207))
)

for relative in [
    "Results/v3/independent_protocol/route_manifest.csv",
    "Results/v4/independent_protocol/parent_episode_manifest.csv"
]:

    table = pd.read_csv(ROOT / relative)

    previous_seeds.update(
        table["seed"].astype(int).tolist()
    )

final_seeds = list(range(501, 557))

pilot_seed = 590

assert len(final_seeds) == N_ROUTES

assert set(final_seeds).isdisjoint(previous_seeds)

assert pilot_seed not in previous_seeds
assert pilot_seed not in final_seeds

print("[PASS] 56 fresh final scenario seeds")
print("[PASS] Separate pilot scenario seed")


print("\n===== BALANCED POLICY EXECUTION ORDER =====")

rng = np.random.default_rng(81027)

permutations = list(
    itertools.permutations(POLICIES)
)

orders = [
    permutations[index % len(permutations)]
    for index in range(N_ROUTES)
]

rng.shuffle(orders)

routes = []
trials = []
protected_paths = []


def add_scenario(
    seed,
    map_name,
    weather,
    family,
    order,
    phase
):

    scenario_id = (
        f"v4live_{phase}_{map_name}_{seed}"
    )

    fault_seed = 250000 + seed

    schedule = make_schedule(
        family,
        fault_seed
    )

    assert schedule.shape == (TICKS, 3)

    assert not schedule[:WARMUP].any()

    assert schedule.any()

    path = DATA / (
        scenario_id + "_faults.csv"
    )

    table = pd.DataFrame(
        schedule.astype(int),
        columns=SENSORS
    )

    table.insert(
        0, "step", np.arange(TICKS)
    )

    table.to_csv(path, index=False)

    reloaded = pd.read_csv(path)

    np.testing.assert_array_equal(
        reloaded[SENSORS].to_numpy(dtype=bool),
        schedule
    )

    previous = np.vstack([
        np.zeros((1, 3), dtype=bool),
        schedule[:-1]
    ])

    onsets = schedule & ~previous

    entry = {
        "scenario_id": scenario_id,
        "phase": phase,
        "seed": seed,
        "map": map_name,
        "weather": weather,
        "fault_family": family,
        "fault_seed": fault_seed,
        "control_steps": TICKS,
        "fault_schedule_path":
            str(path.relative_to(ROOT)),
        "fault_schedule_sha256":
            digest(path),
        "injected_sensor_frames":
            int(schedule.sum()),
        "failure_onsets":
            int(onsets.sum()),
        "simultaneous_failure_frames":
            int((schedule.sum(axis=1) >= 2).sum())
    }

    routes.append(entry)
    protected_paths.append(path)

    for index, policy in enumerate(order, 1):

        trials.append({
            **entry,
            "execution_order": index,
            "policy": policy,
            "trial_id":
                scenario_id + "_" + policy
        })

    print(
        "[PASS]",
        scenario_id,
        "|", family,
        "| Injected sensor-frames:",
        entry["injected_sensor_frames"]
    )


print("\n===== GENERATING SEPARATE PILOT =====")

add_scenario(
    pilot_seed,
    "Town01",
    "ClearNoon",
    "recurrent_fault_pulses",
    POLICIES,
    "pilot"
)


print("\n===== GENERATING FINAL TEST SCENARIOS =====")

for i, seed in enumerate(final_seeds):

    add_scenario(
        seed,
        MAPS[i % len(MAPS)],
        WEATHERS[
            (i + i // 5) % len(WEATHERS)
        ],
        FAMILIES[i % len(FAMILIES)],
        orders[i],
        "final"
    )

route_manifest = pd.DataFrame(routes)

trial_manifest = pd.DataFrame(trials)

final_routes = route_manifest[
    route_manifest["phase"] == "final"
]

final_trials = trial_manifest[
    trial_manifest["phase"] == "final"
]

pilot_trials = trial_manifest[
    trial_manifest["phase"] == "pilot"
]

assert len(final_routes) == 56
assert len(final_trials) == 168
assert len(pilot_trials) == 3

assert route_manifest["scenario_id"].is_unique

assert route_manifest["seed"].is_unique

assert route_manifest[
    "fault_schedule_sha256"
].is_unique

assert trial_manifest["trial_id"].is_unique

assert (
    final_routes.groupby(
        "fault_family"
    ).size() == 14
).all()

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

for _, group in trial_manifest.groupby(
    "scenario_id"
):

    assert set(group["policy"]) == set(POLICIES)

route_path = OUT / "route_manifest.csv"

trial_path = OUT / "trial_manifest.csv"

pilot_path = OUT / "pilot_trial_manifest.csv"

final_path = OUT / "final_trial_manifest.csv"

route_manifest.to_csv(route_path, index=False)

trial_manifest.to_csv(trial_path, index=False)

pilot_trials.to_csv(pilot_path, index=False)

final_trials.to_csv(final_path, index=False)

protected_paths.extend([
    route_path,
    trial_path,
    pilot_path,
    final_path,
    Path(__file__).resolve(),
    source_path
])


print("\n===== FINAL SCENARIO DISTRIBUTION =====")

print(
    final_routes.groupby(
        ["fault_family", "map"]
    ).size().to_string()
)

print("\n===== POLICY ORDER DISTRIBUTION =====")

print(
    pd.crosstab(
        final_trials["policy"],
        final_trials["execution_order"]
    ).to_string()
)


print("\n===== FREEZING EXPERIMENTAL PROTOCOL =====")

dependencies = [
    "Scripts/v5/streaming_hazard.py",
    "Scripts/v5/vehicle_recovery_worker.py",
    "Scripts/v5/vehicle_episode.py",
    "Scripts/v5/verify_live_integration.py",
    "Scripts/v4/recurrence_hazard_features.py",
    "Scripts/v3/streaming_recurrence.py",
    "Scripts/v3/fallback_aware_supervisor.py",
    "Scripts/v3/risk_calibration.py",
    "Scripts/recurrence_memory.py",
    "Scripts/recovery_supervisor.py",
    "Models/v4/selected_predictor.joblib",
    "Models/v4/calibration.json",
    "Models/v3/calibration/proposed_v1.json",
    "Models/proposed/history_aware_recurrence.joblib",
    "Models/baseline_prediction/gradient_boosting.joblib",
    "Configs/v4/frozen_recovery_policy.json",
    "Configs/v3/frozen_recovery_policy.json",
    "Configs/recovery_policy.json",
    "Datasets/processed/research_dataset/training_scaler.json"
]

protected_paths.extend(
    ROOT / path
    for path in dependencies
)

summary = {
    "completed_implementation_step": 81,
    "independent_final_scenarios": 56,
    "pilot_scenarios": 1,
    "policies": 3,
    "planned_final_trials": 168,
    "planned_pilot_trials": 3,
    "total_planned_trials": 171,
    "control_steps_per_trial": TICKS,
    "total_final_control_steps": 168 * TICKS,
    "fault_families": 4,
    "scenarios_per_fault_family": 14,
    "maps": 5,
    "weather_conditions": 6,
    "fresh_scenario_seeds": True,
    "matched_fault_schedules": True,
    "pilot_excluded_from_final_analysis": True,
    "route_geometry_generated": False,
    "live_trials_completed": 0,
    "all_implementation_checks_passed": True
}

protocol = {
    "created_at": datetime.now().isoformat(),
    "summary": summary,
    "policies": POLICIES,
    "primary_comparison": [
        "proposed_v4",
        "short_history_predictive"
    ],
    "secondary_comparison": [
        "proposed_v4",
        "proposed_v3"
    ],
    "fault_families": FAMILIES,
    "fault_injection": "synthetic_telemetry_dropout",
    "initial_fault_free_frames": WARMUP,
    "simulation_delta_seconds": 0.1,
    "primary_vehicle_metric": "paired_route_progress",
    "secondary_vehicle_metrics": [
        "route_completion",
        "collision_free_completion",
        "collision_incident",
        "normal_operation_rate",
        "fallback_rate",
        "healthy_sensor_withholding",
        "unsafe_sensor_trust",
        "premature_restoration_rate",
        "mean_latency_ms",
        "p95_latency_ms"
    ],
    "bootstrap_replicates": 5000,
    "bootstrap_unit": "independent_route_scenario",
    "secondary_multiple_comparison_correction": "Holm",
    "route_generation_rule":
        "Deterministic map and scenario seed",
    "route_geometry_verification":
        "Freeze actual geometry before matched driving; "
        "audit route hashes for duplicates",
    "technical_failure_rule":
        "Preserve failed attempts and retry the same "
        "scenario at most twice; report unresolved failures",
    "behavioral_failure_rule":
        "Retain collisions, excessive fallback, "
        "and incomplete route outcomes",
    "pilot_rule":
        "Technical verification only; pilot outcomes excluded "
        "from final estimates and policy tuning",
    "safety_rule":
        "Report all safety-related outcomes independently; "
        "route progress alone cannot establish safety",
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

verify_hashes(
    protocol["protected_hashes"]
)

print("[PASS] All new experimental artifacts frozen")


print("\n===== FINAL PROTECTED INTEGRITY CHECK =====")

for relative in [
    "Results/v4/protocol/protected_artifacts.json",
    "Results/v4/independent_protocol/frozen_artifacts.json"
]:

    verify_hashes(
        load_json(ROOT / relative)
    )

print("[PASS] Previous research remains unchanged")

print(json.dumps(summary, indent=4))

print("=" * 65)
print("STEP 81 COMPLETED SUCCESSFULLY")
print("=" * 65)

