import json
import hashlib
import time

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

LIVE = ROOT / "Results/v5_extension/reference_vehicle_trials"

PROTOCOL = ROOT / "Results/v5_extension/reference_live_protocol"

OUT = ROOT / "Results/v5_extension/reference_live_statistics"

OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

BOOTSTRAPS = 5000
PERMUTATIONS = 50000
SEED = 2028

PRIMARY = "proposed_v4"
REFERENCE = "dynamic_simplex_reference"
SHORT = "short_history_predictive"

POLICIES = [PRIMARY, REFERENCE, SHORT]


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def save_json(path, value):

    path.write_text(
        json.dumps(value, indent=4, allow_nan=False)
    )


print("=" * 65)
print("STEP 118: INDEPENDENT REFERENCE STATISTICAL ANALYSIS")
print("=" * 65)

print("\n===== VERIFYING STEP 117 =====")

verification = json.loads(
    (LIVE / "verification.json").read_text()
)

assert verification["completed_implementation_step"] == 117
assert verification["completed_trials"] == 168
assert verification["independent_route_scenarios"] == 56
assert verification["all_technical_checks_passed"]
assert verification["matched_routes_verified"]
assert verification["matched_faults_verified"]
assert verification["pilot_excluded_from_final_results"]
assert verification["frozen_artifacts_unchanged"]

frozen = json.loads(
    (PROTOCOL / "frozen_protocol.json").read_text()
)

live_frozen = json.loads(
    (LIVE / "live_artifacts.json").read_text()
)

for name, expected in frozen["protected_hashes"].items():

    assert sha(ROOT / name) == expected, name

for name, expected in live_frozen.items():

    assert sha(ROOT / name) == expected, name

print("[PASS] Frozen experimental artifacts verified")

source_files = [
    LIVE / "verification.json",
    LIVE / "trial_summary.csv",
    LIVE / "live_artifacts.json",
    PROTOCOL / "frozen_protocol.json",
    PROTOCOL / "final_trial_manifest.csv",
    ROOT / "Configs/v5_extension/reference_live_evaluation_protocol.json"
]

source_hashes = {
    str(p.relative_to(ROOT)): sha(p)
    for p in source_files
}

df = pd.read_csv(LIVE / "trial_summary.csv")

manifest = pd.read_csv(
    PROTOCOL / "final_trial_manifest.csv"
)

assert len(df) == 168
assert len(manifest) == 168

assert df["trial_id"].is_unique
assert manifest["trial_id"].is_unique

assert set(df["trial_id"]) == set(manifest["trial_id"])

assert set(df["policy"]) == set(POLICIES)

assert df.groupby("policy").size().eq(56).all()

assert df.groupby("scenario_id").size().eq(3).all()

assert df["scenario_id"].nunique() == 56

assert int(df["control_steps"].sum()) == 100800

assert df.groupby("scenario_id")[
    "route_hash"
].nunique().eq(1).all()

assert df.groupby("scenario_id")[
    "policy"
].nunique().eq(3).all()

for column in [
    "scenario_id",
    "policy",
    "map",
    "weather",
    "fault_family"
]:

    left = df.set_index(
        "trial_id"
    )[column].sort_index()

    right = manifest.set_index(
        "trial_id"
    )[column].sort_index()

    assert left.astype(str).equals(
        right.astype(str)
    ), column

print("\n===== VERIFYING RAW TRIAL EVIDENCE =====")

for row in df.itertuples(index=False):

    folder = LIVE / row.trial_id

    trace = folder / "live_trace.jsonl"

    report = folder / "results.json"

    assert sha(trace) == row.trace_sha256

    assert sha(report) == row.results_sha256

    source_hashes[
        str(trace.relative_to(ROOT))
    ] = row.trace_sha256

    source_hashes[
        str(report.relative_to(ROOT))
    ] = row.results_sha256

print("[PASS] All 168 trial evidence pairs verified")

print("\n===== NORMALIZING METRICS =====")

for column in [
    "route_completed",
    "collision_free_completion",
    "collision_incident"
]:

    normalized = df[column].astype(str).str.lower()

    normalized = normalized.map({
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "1.0": 1,
        "0.0": 0
    })

    assert normalized.notna().all(), column

    df[column] = normalized.astype(int)

metrics = [
    "route_progress",
    "route_completed",
    "collision_free_completion",
    "collision_incident",
    "distance_m",
    "normal_rate",
    "fallback_rate",
    "unsafe_injected_frames",
    "observable_faulty_sensors_trusted",
    "observably_healthy_withheld_frames",
    "premature_restoration_rate",
    "mean_latency_ms",
    "p95_latency_ms"
]

for metric in metrics:

    df[metric] = pd.to_numeric(
        df[metric],
        errors="raise"
    )

    if metric != "premature_restoration_rate":

        assert np.isfinite(
            df[metric].to_numpy()
        ).all(), metric

assert df.groupby("scenario_id")[
    "fault_family"
].nunique().eq(1).all()

assert (
    df.groupby("fault_family")["scenario_id"]
    .nunique().eq(14).all()
)

for metric in [
    "route_progress",
    "normal_rate",
    "fallback_rate"
]:

    assert df[metric].between(0, 1).all()

df["geometry_cluster"] = (
    df["map"].astype(str)
    + ":"
    + df["route_hash"].astype(str)
)

geometry = (
    df[[
        "scenario_id",
        "map",
        "route_hash",
        "geometry_cluster"
    ]]
    .drop_duplicates()
    .sort_values("scenario_id")
)

assert len(geometry) == 56

assert geometry["geometry_cluster"].nunique() == 52

geometry.to_csv(
    OUT / "route_geometry_audit.csv",
    index=False
)

geometry[
    geometry["geometry_cluster"].duplicated(
        keep=False
    )
].to_csv(
    OUT / "repeated_geometry_clusters.csv",
    index=False
)

print("[PASS] 56 matched scenarios")
print("[PASS] 52 unique route geometry clusters")

print("\n===== POLICY PERFORMANCE SUMMARY =====")

summary = df.groupby("policy")[metrics].mean()

summary["trials"] = df.groupby("policy").size()

summary["collision_incident_count"] = (
    df.groupby("policy")["collision_incident"].sum()
)

summary["observable_faulty_sensors_trusted_total"] = (
    df.groupby("policy")[
        "observable_faulty_sensors_trusted"
    ].sum()
)

summary["route_completion_count"] = (
    df.groupby("policy")["route_completed"].sum()
)

summary.to_csv(
    OUT / "policy_comparison.csv"
)

print(summary.to_string())

print("\n===== PAIRED CLUSTER STATISTICAL ANALYSIS =====")

rng = np.random.default_rng(SEED)

cluster_map = geometry.set_index(
    "scenario_id"
)["geometry_cluster"]

bootstrap_records = {}


def paired_test(metric, comparator):

    pivot = df.pivot(
        index="scenario_id",
        columns="policy",
        values=metric
    )

    paired = pivot[
        [PRIMARY, comparator]
    ].dropna()

    if paired.empty:

        return None

    paired = paired.copy()

    paired["difference"] = (
        paired[PRIMARY]
        - paired[comparator]
    )

    paired["cluster"] = cluster_map.loc[
        paired.index
    ]

    clustered = paired.groupby("cluster")[
        "difference"
    ].agg(["sum", "count"])

    sums = clustered["sum"].to_numpy(
        dtype=float
    )

    counts = clustered["count"].to_numpy(
        dtype=float
    )

    n_clusters = len(clustered)

    observed = float(
        paired["difference"].mean()
    )

    sampled = rng.integers(
        0,
        n_clusters,
        size=(BOOTSTRAPS, n_clusters)
    )

    bootstrap = (
        sums[sampled].sum(axis=1)
        / counts[sampled].sum(axis=1)
    )

    lower, upper = np.quantile(
        bootstrap,
        [0.025, 0.975]
    )

    exceed = 0

    for start in range(
        0, PERMUTATIONS, 5000
    ):

        batch = min(
            5000,
            PERMUTATIONS - start
        )

        signs = rng.integers(
            0,
            2,
            size=(batch, n_clusters)
        ) * 2 - 1

        simulated = (
            signs @ sums
        ) / counts.sum()

        exceed += int(
            np.sum(
                np.abs(simulated)
                >= abs(observed) - 1e-12
            )
        )

    p_value = (
        exceed + 1
    ) / (
        PERMUTATIONS + 1
    )

    name = metric + "__" + comparator

    bootstrap_records[name] = bootstrap

    result = {
        "metric": metric,
        "policy": PRIMARY,
        "comparator": comparator,
        "paired_scenarios": len(paired),
        "geometry_clusters": n_clusters,
        "policy_mean": float(
            paired[PRIMARY].mean()
        ),
        "comparator_mean": float(
            paired[comparator].mean()
        ),
        "paired_difference": observed,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "permutation_p_value": float(p_value),
        "interval_excludes_zero": bool(
            lower > 0 or upper < 0
        ),
        "primary_comparison": bool(
            metric == "route_progress"
            and comparator == REFERENCE
        )
    }

    print(
        metric,
        "|", comparator,
        "| Difference:", round(observed, 6),
        "| 95% CI:",
        round(float(lower), 6),
        round(float(upper), 6)
    )

    return result


results = []

primary_result = paired_test(
    "route_progress",
    REFERENCE
)

assert primary_result is not None

results.append(primary_result)

secondary_metrics = [
    "route_completed",
    "collision_free_completion",
    "collision_incident",
    "normal_rate",
    "fallback_rate",
    "observably_healthy_withheld_frames",
    "unsafe_injected_frames",
    "premature_restoration_rate",
    "mean_latency_ms",
    "p95_latency_ms"
]

for comparator in [REFERENCE, SHORT]:

    comparison_metrics = list(
        secondary_metrics
    )

    if comparator == SHORT:

        comparison_metrics.insert(
            0, "route_progress"
        )

    for metric in comparison_metrics:

        result = paired_test(
            metric,
            comparator
        )

        if result is not None:

            results.append(result)

statistics = pd.DataFrame(results)

statistics["holm_adjusted_p"] = np.nan

secondary_index = statistics.index[
    ~statistics["primary_comparison"]
]

ordered = statistics.loc[
    secondary_index
].sort_values(
    "permutation_p_value"
)

m = len(ordered)

running = 0.0

for rank, (index, row) in enumerate(
    ordered.iterrows()
):

    adjusted = min(
        1.0,
        (m - rank)
        * row["permutation_p_value"]
    )

    running = max(
        running,
        adjusted
    )

    statistics.loc[
        index,
        "holm_adjusted_p"
    ] = running

statistics.to_csv(
    OUT / "paired_reference_statistics.csv",
    index=False
)

pd.DataFrame(
    bootstrap_records
).to_csv(
    OUT / "bootstrap_distributions.csv.gz",
    index=False,
    compression="gzip"
)

print("[PASS] Paired bootstrap completed")
print("[PASS] Cluster permutation tests completed")
print("[PASS] Holm correction completed")

print("\n===== FAULT FAMILY COMPARISON =====")

family_metrics = [
    "route_progress",
    "route_completed",
    "collision_incident",
    "normal_rate",
    "fallback_rate",
    "observable_faulty_sensors_trusted",
    "observably_healthy_withheld_frames",
    "premature_restoration_rate",
    "mean_latency_ms"
]

family = (
    df.groupby([
        "fault_family",
        "policy"
    ])[family_metrics]
    .mean()
    .reset_index()
)

family["analysis_scope"] = "descriptive"

family.to_csv(
    OUT / "fault_family_comparison.csv",
    index=False
)

print(
    family[[
        "fault_family",
        "policy",
        "route_progress",
        "fallback_rate"
    ]].to_string(index=False)
)

print("\n===== OBSERVED SAFETY COMPARISON =====")

safety = df.groupby("policy").agg(
    trials=("trial_id", "count"),
    collision_incidents=(
        "collision_incident", "sum"
    ),
    unsafe_injected_frames=(
        "unsafe_injected_frames", "sum"
    ),
    observable_faulty_sensors_trusted=(
        "observable_faulty_sensors_trusted", "sum"
    )
)

safety.to_csv(
    OUT / "observed_safety_comparison.csv"
)

print(safety.to_string())

primary_safe = bool(
    safety.loc[
        PRIMARY,
        "collision_incidents"
    ] == 0
    and safety.loc[
        PRIMARY,
        "observable_faulty_sensors_trusted"
    ] == 0
)

positive_interval = bool(
    primary_result["ci_lower"] > 0
)

negative_interval = bool(
    primary_result["ci_upper"] < 0
)

superiority = bool(
    positive_interval
    and primary_safe
)

if superiority:

    conclusion = (
        "V4 route-progress superiority over the "
        "reference is statistically supported and "
        "the specified observed safety gate passed."
    )

elif negative_interval:

    conclusion = (
        "V4 route-progress inferiority relative "
        "to the reference is statistically supported."
    )

elif positive_interval:

    conclusion = (
        "Positive route-progress difference supported, "
        "but the observed safety gate did not pass."
    )

else:

    conclusion = (
        "The confidence interval does not establish "
        "route-progress superiority or inferiority."
    )

print("\n===== PRIMARY RESEARCH CONCLUSION =====")

print(conclusion)

print("\n===== FINAL PROTECTED ARTIFACT VERIFICATION =====")

for name, expected in source_hashes.items():

    assert sha(ROOT / name) == expected, name

for name, expected in frozen[
    "protected_hashes"
].items():

    assert sha(ROOT / name) == expected, name

for name, expected in live_frozen.items():

    assert sha(ROOT / name) == expected, name

save_json(
    OUT / "source_hashes.json",
    source_hashes
)

result = {
    "completed_implementation_step": 118,
    "independent_live_trials": 168,
    "matched_scenarios": 56,
    "unique_geometry_clusters": 52,
    "repeated_geometry_adjustment": True,
    "control_steps": 100800,
    "compared_policies": 3,
    "fault_families": 4,
    "bootstrap_replicates": BOOTSTRAPS,
    "permutation_replicates": PERMUTATIONS,
    "analysis_random_seed": SEED,
    "bootstrap_unit": "Unique route geometry cluster",
    "bootstrap_weighting": "Scenario-weighted",
    "permutation_assumption": (
        "Cluster-level sign exchangeability under null"
    ),
    "confidence_level": 0.95,
    "primary_metric": "route_progress",
    "primary_policy": PRIMARY,
    "primary_comparator": REFERENCE,
    "v4_route_progress": primary_result["policy_mean"],
    "reference_route_progress": primary_result[
        "comparator_mean"
    ],
    "primary_difference_pp": (
        primary_result["paired_difference"] * 100
    ),
    "primary_ci_lower_pp": (
        primary_result["ci_lower"] * 100
    ),
    "primary_ci_upper_pp": (
        primary_result["ci_upper"] * 100
    ),
    "primary_permutation_p_value": (
        primary_result["permutation_p_value"]
    ),
    "v4_observed_safety_gate_passed": primary_safe,
    "v4_route_progress_superiority_supported": (
        positive_interval
    ),
    "v4_route_progress_inferiority_supported": (
        negative_interval
    ),
    "v4_reference_superiority_established": superiority,
    "primary_conclusion": conclusion,
    "secondary_correction": "Holm",
    "secondary_comparisons": m,
    "secondary_intervals": "Exploratory pointwise",
    "undefined_restoration_rates": (
        "Excluded only from corresponding paired metric"
    ),
    "fault_family_scope": "Descriptive",
    "pilot_excluded": True,
    "reference_live_evaluation_completed": True,
    "reference_is_exact_original_system": False,
    "original_dynamic_simplex_reproduced": False,
    "direct_original_system_superiority_established": False,
    "optimized_v5_recovery_included": False,
    "recovery_availability_resolved": False,
    "v5_live_recovery_superiority_established": False,
    "real_world_safety_certified": False,
    "new_simulations_executed": 0,
    "models_retrained": False,
    "test_based_policy_selection": False,
    "previous_evidence_unchanged": True,
    "execution_seconds": round(
        time.perf_counter() - START,
        3
    ),
    "all_statistical_checks_passed": True
}

save_json(
    OUT / "verification.json",
    result
)

print("[PASS] All frozen evidence unchanged")

print(json.dumps(result, indent=4))

print("=" * 65)
print("STEP 118 COMPLETED SUCCESSFULLY")
print("=" * 65)
