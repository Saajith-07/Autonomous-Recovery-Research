import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

SOURCE = ROOT / "Results/v5/v4_vehicle_trials"
PROTOCOL = ROOT / "Results/v5/v4_live_protocol"
OUT = ROOT / "Results/v5/live_statistics"

OUT.mkdir(parents=True, exist_ok=True)

BOOTSTRAPS = 5000
PERMUTATIONS = 50000

rng = np.random.default_rng(8401)

V4 = "proposed_v4"
V3 = "proposed_v3"
BASE = "short_history_predictive"

POLICIES = [BASE, V3, V4]


def digest(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


print("=" * 65)
print("V4 INDEPENDENT LIVE STATISTICAL ANALYSIS")
print("=" * 65)

print("\n===== FROZEN ARTIFACT VERIFICATION =====")

protected = json.loads(
    (PROTOCOL / "frozen_protocol.json").read_text()
)["protected_hashes"]

live = json.loads(
    (SOURCE / "live_artifacts.json").read_text()
)

for path, expected in protected.items():
    assert digest(ROOT / path) == expected, path

for path, expected in live.items():
    assert digest(ROOT / path) == expected, path

print("[PASS] Frozen experimental artifacts unchanged")

verification = json.loads(
    (SOURCE / "verification.json").read_text()
)

assert verification["completed_trials"] == 168
assert verification["independent_route_scenarios"] == 56
assert verification["all_technical_checks_passed"]
assert verification["pilot_excluded_from_final_results"]
assert verification["matched_routes_verified"]
assert verification["matched_faults_verified"]
assert verification["total_control_steps"] == 100800

df = pd.read_csv(SOURCE / "trial_summary.csv")

manifest = pd.read_csv(
    PROTOCOL / "final_trial_manifest.csv"
)

assert len(df) == 168
assert df.trial_id.is_unique
assert set(df.trial_id) == set(manifest.trial_id)
assert set(df.policy) == set(POLICIES)
assert df.scenario_id.nunique() == 56
assert df.control_steps.sum() == 100800
assert (df.control_steps == 600).all()

assert df.groupby("scenario_id").size().eq(3).all()

assert df.groupby("scenario_id").policy.nunique().eq(3).all()

assert df.groupby("scenario_id").route_hash.nunique().eq(1).all()

assert df.groupby("scenario_id").fault_family.nunique().eq(1).all()

assert df.groupby("scenario_id").injected_sensor_frames.nunique().eq(1).all()

for column in [
    "scenario_id",
    "policy",
    "map",
    "weather",
    "fault_family"
]:
    if column in manifest.columns:
        a = df.set_index("trial_id")[column].sort_index()
        b = manifest.set_index("trial_id")[column].sort_index()

        assert a.equals(b), column

print("[PASS] Final trial identities and pairing verified")

print("\n===== RAW EVIDENCE INTEGRITY =====")

source_hashes = {}

for path in [
    SOURCE / "trial_summary.csv",
    SOURCE / "verification.json",
    SOURCE / "live_artifacts.json",
    PROTOCOL / "frozen_protocol.json",
    PROTOCOL / "final_trial_manifest.csv"
]:
    source_hashes[str(path.relative_to(ROOT))] = digest(path)

for row in df.itertuples(index=False):

    folder = SOURCE / row.trial_id

    for filename, checksum in [
        ("live_trace.jsonl", row.trace_sha256),
        ("results.json", row.results_sha256)
    ]:
        path = folder / filename

        actual = digest(path)

        assert actual == checksum, str(path)

        source_hashes[
            str(path.relative_to(ROOT))
        ] = actual

print("[PASS] All 168 trial traces and results verified")

routes = df[
    ["scenario_id", "route_hash"]
].drop_duplicates()

assert len(routes) == 56
assert routes.route_hash.nunique() == 55

duplicates = routes[
    routes.duplicated("route_hash", keep=False)
]

duplicates.to_csv(
    OUT / "repeated_geometry_audit.csv",
    index=False
)

print("[PASS] 55 unique geometry clusters identified")

METRICS = [
    "route_progress",
    "route_completed",
    "collision_free_completion",
    "collision_incident",
    "distance_m",
    "normal_rate",
    "fallback_rate",
    "unsafe_injected_frames",
    "observably_healthy_withheld_frames",
    "evaluable_restorations",
    "premature_restorations",
    "premature_restoration_rate",
    "mean_latency_ms",
    "p95_latency_ms"
]

for metric in METRICS:

    converted = df[metric].replace({
        "True": 1,
        "False": 0,
        "true": 1,
        "false": 0
    })

    df[metric] = pd.to_numeric(
        converted, errors="raise"
    ).astype(float)

assert (
    df.premature_restorations
    <= df.evaluable_restorations
).all()

# A restoration rate is undefined with no
# evaluable restoration opportunities.

df["premature_restoration_rate"] = (
    df.premature_restorations
    / df.evaluable_restorations.replace(0, np.nan)
)

for metric in METRICS:
    if metric != "premature_restoration_rate":
        assert np.isfinite(df[metric]).all(), metric


print("\n===== POLICY PERFORMANCE =====")

summary = df.groupby("policy")[METRICS].mean()

summary.insert(
    0, "trials", df.groupby("policy").size()
)

for metric in [
    "route_completed",
    "collision_free_completion",
    "collision_incident",
    "unsafe_injected_frames",
    "observably_healthy_withheld_frames",
    "evaluable_restorations",
    "premature_restorations"
]:
    summary["total_" + metric] = (
        df.groupby("policy")[metric].sum()
    )

summary["pooled_premature_restoration_rate"] = (
    summary.total_premature_restorations
    / summary.total_evaluable_restorations.replace(
        0, np.nan
    )
)

summary.to_csv(OUT / "vehicle_comparison.csv")

print(summary.transpose().round(6).to_string())


def paired_data(metric, comparator):

    wide = df.pivot(
        index="scenario_id",
        columns="policy",
        values=metric
    )

    paired = wide[[V4, comparator]].dropna()

    paired = paired.join(
        routes.set_index("scenario_id")
    )

    paired["difference"] = (
        paired[V4] - paired[comparator]
    )

    return paired


def cluster_statistics(paired, cluster_column):

    groups = paired.groupby(cluster_column).difference

    sums = groups.sum().to_numpy(dtype=float)
    counts = groups.size().to_numpy(dtype=float)

    n = len(sums)

    if n < 2:
        return np.nan, np.nan, np.nan

    observed = sums.sum() / counts.sum()

    samples = rng.integers(
        0, n, size=(BOOTSTRAPS, n)
    )

    bootstrap = (
        sums[samples].sum(axis=1)
        / counts[samples].sum(axis=1)
    )

    low, high = np.quantile(
        bootstrap, [0.025, 0.975]
    )

    extreme = 0
    remaining = PERMUTATIONS

    while remaining:

        batch = min(remaining, 2000)

        signs = rng.integers(
            0, 2, size=(batch, n)
        ) * 2 - 1

        permuted = (
            signs @ sums
        ) / counts.sum()

        extreme += np.count_nonzero(
            np.abs(permuted)
            >= abs(observed) - 1e-12
        )

        remaining -= batch

    p = (extreme + 1) / (PERMUTATIONS + 1)

    return float(low), float(high), float(p)


print("\n===== PAIRED CLUSTER STATISTICS =====")

rows = []

for comparator in [BASE, V3]:

    for metric in METRICS:

        paired = paired_data(metric, comparator)

        primary = (
            comparator == BASE
            and metric == "route_progress"
        )

        low, high, p = cluster_statistics(
            paired, "route_hash"
        )

        rows.append({
            "proposed": V4,
            "comparator": comparator,
            "metric": metric,
            "analysis_role":
                "primary" if primary else "secondary",
            "matched_scenarios": len(paired),
            "geometry_clusters":
                paired.route_hash.nunique(),
            "excluded_undefined_pairs":
                56 - len(paired),
            "proposed_mean": paired[V4].mean(),
            "baseline_mean": paired[comparator].mean(),
            "mean_paired_difference":
                paired.difference.mean(),
            "ci_lower": low,
            "ci_upper": high,
            "p_value": p
        })

stats = pd.DataFrame(rows)

# Holm correction across secondary comparisons.

stats["holm_adjusted_p"] = np.nan

mask = (
    stats.analysis_role.eq("secondary")
    & stats.p_value.notna()
)

indices = (
    stats.loc[mask]
    .sort_values("p_value")
    .index
)

running = 0.0

for rank, index in enumerate(indices):

    adjusted = min(
        1.0,
        stats.loc[index, "p_value"]
        * (len(indices) - rank)
    )

    running = max(running, adjusted)

    stats.loc[
        index, "holm_adjusted_p"
    ] = running

stats.to_csv(
    OUT / "paired_vehicle_statistics.csv",
    index=False
)

print(stats[[
    "comparator",
    "metric",
    "matched_scenarios",
    "mean_paired_difference",
    "ci_lower",
    "ci_upper",
    "p_value",
    "holm_adjusted_p"
]].round(6).to_string(index=False))


print("\n===== PRIMARY SENSITIVITY ANALYSIS =====")

primary_pairs = paired_data(
    "route_progress", BASE
).reset_index()

low, high, p = cluster_statistics(
    primary_pairs, "scenario_id"
)

sensitivity = {
    "comparison": "V4 versus short-history",
    "metric": "route_progress",
    "scenario_clusters": 56,
    "mean_difference":
        float(primary_pairs.difference.mean()),
    "ci_lower": low,
    "ci_upper": high,
    "p_value": p,
    "classification":
        "Scenario-level sensitivity analysis"
}

(OUT / "primary_sensitivity.json").write_text(
    json.dumps(sensitivity, indent=4)
)

print(json.dumps(sensitivity, indent=4))


print("\n===== FAULT FAMILY PERFORMANCE =====")

families = df.groupby(
    ["fault_family", "policy"]
)[METRICS].mean().reset_index()

families.to_csv(
    OUT / "fault_family_comparison.csv",
    index=False
)

print(families[[
    "fault_family",
    "policy",
    "route_progress",
    "normal_rate",
    "fallback_rate",
    "premature_restorations",
    "collision_incident"
]].round(6).to_string(index=False))


print("\n===== FINAL INTEGRITY VERIFICATION =====")

for path, expected in source_hashes.items():
    assert digest(ROOT / path) == expected, path

for path, expected in protected.items():
    assert digest(ROOT / path) == expected, path

for path, expected in live.items():
    assert digest(ROOT / path) == expected, path

(OUT / "source_hashes.json").write_text(
    json.dumps(source_hashes, indent=4)
)

print("[PASS] All original evidence unchanged")

primary = stats[
    stats.analysis_role.eq("primary")
].iloc[0]

superiority = bool(
    primary.ci_lower > 0
    and primary.p_value < 0.05
)

inferiority = bool(
    primary.ci_upper < 0
    and primary.p_value < 0.05
)

result = {
    "completed_implementation_step": 84,
    "completed_live_trials": 168,
    "matched_scenarios": 56,
    "unique_geometry_clusters": 55,
    "control_steps": 100800,
    "compared_policies": 3,
    "fault_families": 4,
    "bootstrap_replicates": BOOTSTRAPS,
    "permutation_replicates": PERMUTATIONS,
    "primary_metric": "route_progress",
    "primary_comparator": BASE,
    "v4_route_progress":
        float(primary.proposed_mean),
    "baseline_route_progress":
        float(primary.baseline_mean),
    "primary_paired_difference":
        float(primary.mean_paired_difference),
    "primary_ci_lower":
        float(primary.ci_lower),
    "primary_ci_upper":
        float(primary.ci_upper),
    "primary_p_value":
        float(primary.p_value),
    "v4_live_superiority_supported": superiority,
    "v4_live_inferiority_supported": inferiority,
    "secondary_correction": "Holm",
    "confidence_intervals":
        "Pointwise paired bootstrap intervals",
    "bootstrap_unit":
        "Unique route geometry; scenario-weighted",
    "permutation_assumption":
        "Cluster-level exchangeability under null",
    "secondary_analysis_scope": "Exploratory",
    "fault_family_analysis_scope": "Descriptive",
    "undefined_restoration_rates":
        "Excluded only from corresponding rate comparisons",
    "geometry_adjustment":
        "Conservative adjustment after geometry audit",
    "pilot_excluded": True,
    "model_retraining_performed": False,
    "test_based_policy_selection_performed": False,
    "original_evidence_unchanged": True,
    "real_world_safety_certified": False,
    "all_statistical_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(result, indent=4)
)

print(json.dumps(result, indent=4))

print("=" * 65)
print("STEP 84 COMPLETED SUCCESSFULLY")
print("=" * 65)
