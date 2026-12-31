import sys
import json
import hashlib
import subprocess

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from scipy.stats import nct, t

ROOT = Path.cwd()

OUT = ROOT / "Results/v3/protocol"

SNAPSHOT = OUT / "protected_artifacts.json"

DESTINATION = Path(
    "/mnt/a/Autonomous_Recovery_Research/Final_Deliverables"
)

ARCHIVES = {
    str(
        DESTINATION /
        "20261223_234632" /
        "Autonomous_Recovery_Research_Final.zip"
    ):
        "3463d9f3002cc4adaf0d7767b674f846dfb514d9cbb7e1fda957087799cd7e1c",

    str(
        DESTINATION /
        "20261224_113012_524113" /
        "Autonomous_Recovery_Research_Expanded_Final.zip"
    ):
        "15800240e65484df7036696464daad21ee44ba4ac0ad32a67794e0c67e54bce3"
}

def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def save_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True)
    )

def passed(message):
    print("[PASS]", message, flush=True)

def verify_archives():

    for name, expected in ARCHIVES.items():

        path = Path(name)

        assert path.is_file(), name
        assert sha256(path) == expected, name

        passed(path.name + " unchanged")

def verify_original_repository():

    repo = ROOT / "Baselines/Dynamic_Simplex"

    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True
    ).strip()

    assert commit == (
        "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
    )

    status = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"],
        text=True
    ).strip()

    assert status == ""

    passed("Original Dynamic Simplex repository unchanged")

def verify_protected_artifacts():

    snapshot = json.loads(SNAPSHOT.read_text())

    for name, expected in snapshot["files"].items():

        path = ROOT / name

        assert path.is_file(), "Missing: " + name

        assert sha256(path) == expected, (
            "Protected artifact changed: " + name
        )

    verify_archives()
    verify_original_repository()

    passed(
        str(len(snapshot["files"])) +
        " protected artifacts verified"
    )

if "--verify" in sys.argv:

    verify_protected_artifacts()
    sys.exit(0)

print("=" * 65)
print("PHASE 3 RESEARCH PROTOCOL AND STATISTICAL PLANNING")
print("=" * 65)

assert not SNAPSHOT.exists(), (
    "Phase 3 protection snapshot already exists. "
    "Use --verify instead of overwriting it."
)

print("\n===== ORIGINAL RESEARCH ARCHIVES =====")

verify_archives()
verify_original_repository()

print("\n===== EXISTING MODEL VERIFICATION =====")

models = {
    "Models/proposed/history_aware_recurrence.joblib":
        "9306f9daebe92179fdde64cea3a5dd416c439c2f26302e4769c0f9405d1cee02",

    "Models/v2/robust_predictor.joblib":
        "17b0609cf639fdf07bf5b59cf104d61fe014a76e9d0554cd492bfdd6d0416d6f"
}

for filename, expected in models.items():

    assert sha256(ROOT / filename) == expected

    passed(filename)

print("\n===== PRESERVING EXISTING RESEARCH FILES =====")

protected_roots = [
    "Configs",
    "Datasets",
    "Models",
    "Scripts",
    "Results",
    "Dashboard",
    "Documentation",
    "Tests"
]

protected = {}

for directory in protected_roots:

    folder = ROOT / directory

    assert folder.is_dir(), directory

    count = 0

    for path in sorted(folder.rglob("*")):

        if not path.is_file() or path.is_symlink():
            continue

        relative = path.relative_to(ROOT)

        if "v3" in relative.parts:
            continue

        if any(
            part.startswith(".") or part == "__pycache__"
            for part in relative.parts
        ):
            continue

        if path.suffix.lower() in {
            ".pyc", ".pyo", ".lock", ".tmp"
        }:
            continue

        protected[relative.as_posix()] = sha256(path)

        count += 1

    print(directory, ":", count, "protected files")

print("\n===== LOADING PREVIOUS LIVE TRIAL EVIDENCE =====")

trial_root = ROOT / "Results/v2/vehicle_trials"

policies = [
    "short_history_predictive",
    "proposed_risk_aware",
    "v2_conservative"
]

records = []

for path in sorted(trial_root.glob("v2_*/results.json")):

    report = json.loads(path.read_text())

    assert report["all_passed"], str(path)
    assert report["recorded_control_steps"] == 600

    policy = report["policy"]

    assert policy in policies

    records.append({
        "seed": int(report["seed"]),
        "policy": policy,
        "map": report["map"],
        "route_hash": report["route_hash"],
        "route_progress": float(report["route_progress"]),
        "route_completed": bool(report["route_completed"]),
        "fault_family": report["fault_family"],
        "latency_ms":
            float(report["mean_roundtrip_latency_ms"])
    })

df = pd.DataFrame(records)

assert len(df) == 18, (
    "Expected 18 completed trials, found " + str(len(df))
)

assert df["seed"].nunique() == 6

assert not df.duplicated(
    subset=["seed", "policy"]
).any()

for seed, group in df.groupby("seed"):

    assert len(group) == 3
    assert set(group["policy"]) == set(policies)
    assert group["route_hash"].nunique() == 1
    assert group["map"].nunique() == 1
    assert group["fault_family"].nunique() == 1

passed("All six matched pilot route scenarios verified")

df.to_csv(
    OUT / "pilot_vehicle_trials.csv",
    index=False
)

print("\n===== PAIRED PILOT EFFECT ANALYSIS =====")

paired = df.pivot(
    index="seed",
    columns="policy",
    values="route_progress"
)

paired["v1_minus_baseline"] = (
    paired["proposed_risk_aware"] -
    paired["short_history_predictive"]
)

paired["v2_minus_baseline"] = (
    paired["v2_conservative"] -
    paired["short_history_predictive"]
)

paired.to_csv(
    OUT / "paired_pilot_route_effects.csv"
)

print(paired.to_string())

differences = paired[
    "v1_minus_baseline"
].to_numpy()

pilot_mean = float(np.mean(differences))

pilot_sd = float(
    np.std(differences, ddof=1)
)

assert np.isfinite(pilot_sd)
assert pilot_sd > 0

print("\nPilot route progress difference:", pilot_mean)
print("Paired standard deviation:", pilot_sd)

print("\n===== STATISTICAL POWER PLANNING =====")

ALPHA = 0.05
TARGET_POWER = 0.80
MINIMUM_PLANNED_ROUTES = 30

def paired_power(n, effect, sd):

    degrees = n - 1

    critical = t.ppf(
        1 - ALPHA / 2,
        df=degrees
    )

    noncentrality = (
        effect / sd
    ) * np.sqrt(n)

    power = (
        nct.sf(
            critical,
            degrees,
            noncentrality
        ) +
        nct.cdf(
            -critical,
            degrees,
            noncentrality
        )
    )

    return float(power)

def required_routes(effect, sd):

    for n in range(3, 5001):

        if paired_power(n, effect, sd) >= TARGET_POWER:
            return n

    return None

power_results = []

# Hypothetical meaningful route-progress improvements.
# These are planning assumptions, not observed improvements.

for effect in [0.05, 0.10, 0.15, 0.20]:

    required = required_routes(
        effect,
        pilot_sd
    )

    power_30 = paired_power(
        30,
        effect,
        pilot_sd
    )

    row = {
        "target_route_progress_difference": effect,
        "target_difference_percentage_points":
            effect * 100,
        "pilot_paired_standard_deviation": pilot_sd,
        "power_with_30_routes": power_30,
        "required_independent_routes": required,
        "trials_for_three_policies":
            None if required is None else required * 3
    }

    power_results.append(row)

power_df = pd.DataFrame(power_results)

power_df.to_csv(
    OUT / "statistical_power_analysis.csv",
    index=False
)

print(power_df.round(4).to_string(index=False))

primary_required = required_routes(
    effect=0.10,
    sd=pilot_sd
)

recommended_routes = (
    None
    if primary_required is None
    else max(
        MINIMUM_PLANNED_ROUTES,
        primary_required
    )
)

print("\n===== PHASE 3 EXPERIMENTAL PROTOCOL =====")

protocol = {

    "phase": 3,

    "project":
        "History-Aware Sensor Failure Recurrence "
        "Prediction and Risk-Aware Recovery",

    "development_environment":
        "research311",

    "existing_models_frozen": True,

    "previous_test_sets":
        "Historical benchmark evidence only",

    "final_test_sets":
        "Fresh independent scenarios required",

    "new_test_seeds":
        "Assigned and frozen before final experiments",

    "prediction": {

        "history_frames": 60,

        "forecast_horizon_frames": 20,

        "primary_metric": "average_precision",

        "secondary_metrics": [
            "roc_auc",
            "f1",
            "precision",
            "recall",
            "brier_score",
            "calibration_error"
        ],

        "training_seed_targets": [
            42, 43, 44, 45, 46
        ],

        "threshold_selection":
            "Validation only",

        "normalization":
            "Training split only",

        "final_test_model_selection": False
    },

    "vehicle_evaluation": {

        "primary_metric": "paired_route_progress",

        "secondary_metrics": [
            "route_completion",
            "collision_free_completion",
            "collision_incidents",
            "unsafe_trusted_sensor_frames",
            "premature_restoration_rate",
            "healthy_sensor_withholding",
            "fallback_rate",
            "normal_operation_rate",
            "mean_latency_ms",
            "p95_latency_ms"
        ],

        "reference_policy":
            "short_history_predictive",

        "compared_policies_target": 3,

        "minimum_independent_routes": 30,

        "meaningful_route_progress_difference": 0.10,

        "required_routes_from_pilot":
            primary_required,

        "recommended_independent_routes":
            recommended_routes,

        "recommended_total_trials":
            None
            if recommended_routes is None
            else recommended_routes * 3,

        "same_route_per_policy": True,

        "same_injected_fault_schedule": True,

        "same_simulation_budget": True,

        "exclude_failed_behavioral_outcomes": False,

        "incomplete_simulator_runs":
            "Preserve evidence and retry according "
            "to a predefined technical-failure rule"
    },

    "statistical_analysis": {

        "significance_level": ALPHA,

        "target_power": TARGET_POWER,

        "bootstrap_replicates": 5000,

        "bootstrap_unit":
            "Independent parent episode or route",

        "paired_permutation_testing": True,

        "multiple_comparison_correction":
            "Holm",

        "pilot_route_count": 6,

        "pilot_mean_route_progress_difference":
            pilot_mean,

        "pilot_paired_standard_deviation":
            pilot_sd,

        "power_calculation_scope":
            "Approximate paired t-test planning "
            "for route progress only",

        "limitations": [
            "Pilot variance estimated from six routes",
            "Effect size is a planning assumption",
            "Route progress is bounded",
            "Prediction AP requires separate "
            "cluster-level uncertainty assessment",
            "Collision outcomes require separate "
            "event-rate analysis"
        ]
    },

    "research_claims": {

        "original_dynamic_simplex_reproduced": False,

        "original_checkpoint_access_pending": True,

        "novelty_verified": False,

        "real_world_safety_certified": False,

        "publication_acceptance_guaranteed": False
    }
}

save_json(
    ROOT / "Configs/v3/research_protocol.json",
    protocol
)

print(json.dumps(protocol, indent=2))

print("\n===== SAVING PROTECTED ARTIFACT SNAPSHOT =====")

save_json(
    SNAPSHOT,
    {
        "created_at": datetime.now().isoformat(),
        "files": protected,
        "archives": ARCHIVES,
        "original_repository_commit":
            "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
    }
)

print("\n===== FINAL INTEGRITY VERIFICATION =====")

verify_protected_artifacts()

report = {

    "completed_implementation_step": 51,

    "protected_source_and_evidence_files":
        len(protected),

    "protected_verified_archives": 2,

    "pilot_independent_routes": 6,

    "pilot_completed_trials": 18,

    "pilot_paired_sd": pilot_sd,

    "target_statistical_power": TARGET_POWER,

    "significance_level": ALPHA,

    "minimum_independent_routes": 30,

    "recommended_independent_routes":
        recommended_routes,

    "recommended_total_live_trials":
        None
        if recommended_routes is None
        else recommended_routes * 3,

    "bootstrap_replicates_planned": 5000,

    "new_experimental_protocol_created": True,

    "new_models_trained": False,

    "new_independent_tests_generated": False,

    "original_artifacts_preserved": True,

    "all_implementation_checks_passed": True
}

save_json(
    OUT / "verification.json",
    report
)

print(json.dumps(report, indent=2))

print("\n" + "=" * 65)
print("STEP 51 COMPLETED SUCCESSFULLY")
print("=" * 65)
