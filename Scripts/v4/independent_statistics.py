import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

ROOT = Path.cwd()

SOURCE = ROOT / "Results/v4/independent_evaluation"

OUT = ROOT / "Results/v4/statistical_analysis"

REPLICATES = 5000

started = time.perf_counter()

def sha(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def load_json(path):
    return json.loads(path.read_text())

def verify_hashes(inventory):

    for name, expected in inventory.items():
        assert sha(ROOT / name) == expected, name


print("=" * 65)
print("V4 PAIRED INDEPENDENT STATISTICAL ANALYSIS")
print("=" * 65)

verification = load_json(
    SOURCE / "verification.json"
)

assert verification["all_implementation_checks_passed"]

assert verification["independent_parent_episodes"] == 30

assert verification["derived_fault_episodes"] == 120

assert not verification["model_retraining_performed"]

assert not verification["test_based_threshold_selection"]

freeze = load_json(
    SOURCE / "evaluation_freeze.json"
)

verify_hashes(freeze["model_artifacts"])
verify_hashes(freeze["input_hashes"])

print("[PASS] Frozen models and input evidence verified")

files = [
    "verification.json",
    "evaluation_freeze.json",
    "matched_predictions.csv.gz",
    "prediction_comparison.csv",
    "episode_recovery_results.csv",
    "recovery_comparison.csv",
    "batch_latency_summary.csv"
]

source_hashes = {
    name: sha(SOURCE / name)
    for name in files
}

print("===== LOADING INDEPENDENT PREDICTION RESULTS =====")

pred = pd.read_csv(
    SOURCE / "matched_predictions.csv.gz"
)

parents = sorted(
    pred["parent_episode_id"].unique()
)

assert len(parents) == 30

assert len(pred) == verification[
    "matched_prediction_targets"
]

assert pred["episode_id"].nunique() == 120

assert not pred.duplicated([
    "episode_id",
    "frame_index",
    "sensor_index"
]).any()

y = pred["target"].to_numpy(dtype=np.int8)

assert np.isin(y, [0, 1]).all()

groups = pd.Categorical(
    pred["parent_episode_id"],
    categories=parents
).codes.astype(np.int64)

assert (groups >= 0).all()

rng = np.random.default_rng(42)

counts = rng.multinomial(
    len(parents),
    np.full(
        len(parents),
        1 / len(parents)
    ),
    size=REPLICATES
)

assert counts.shape == (5000, 30)

assert (counts.sum(axis=1) == 30).all()

np.save(
    OUT / "parent_bootstrap_counts.npy",
    counts
)

print("[PASS] 5,000 independent-parent bootstrap samples fixed")

print("===== POOLED PREDICTION COMPARISON =====")

comparison = pd.read_csv(
    SOURCE / "prediction_comparison.csv"
)

pooled = comparison[
    (comparison["population"] == "ground_truth_eligible")
    & (comparison["fault_family"] == "pooled")
].sort_values(
    "average_precision",
    ascending=False
)

print(
    pooled[[
        "model",
        "targets",
        "positive_rate",
        "average_precision",
        "roc_auc",
        "brier_score",
        "f1_at_0_5"
    ]].round(6).to_string(index=False)
)

models = [
    "short_history",
    "proposed_v1",
    "proposed_v2",
    "proposed_v3",
    "gru",
    "tcn",
    "transformer",
    "survival",
    "proposed_v4_raw",
    "proposed_v4"
]

primary = "proposed_v4_raw"

baseline = "short_history"

def prepare_ap(target, probability, parent_codes):

    order = np.argsort(
        -probability,
        kind="stable"
    )

    p = probability[order]

    yy = target[order].astype(np.float64)

    gg = parent_codes[order]

    boundaries = np.r_[
        0,
        np.flatnonzero(
            p[1:] != p[:-1]
        ) + 1
    ]

    return yy, gg, boundaries

def weighted_ap(prepared, multiplicity):

    yy, gg, boundaries = prepared

    weights = multiplicity[gg].astype(
        np.float64
    )

    positive = np.add.reduceat(
        weights * yy,
        boundaries
    )

    total = np.add.reduceat(
        weights,
        boundaries
    )

    tp = np.cumsum(positive)

    seen = np.cumsum(total)

    number_positive = tp[-1]

    if (
        number_positive == 0
        or number_positive == seen[-1]
    ):
        return np.nan

    precision = np.divide(
        tp,
        seen,
        out=np.zeros_like(tp),
        where=seen > 0
    )

    return float(
        np.dot(
            positive,
            precision
        ) / number_positive
    )

print("===== PAIRED POOLED AP BOOTSTRAP =====")

bootstrap = {}

observed = {}

for name in models:

    probability = pred[name].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(probability).all()

    prepared = prepare_ap(
        y,
        probability,
        groups
    )

    observed[name] = float(
        average_precision_score(
            y,
            probability
        )
    )

    reproduced = weighted_ap(
        prepared,
        np.ones(30)
    )

    np.testing.assert_allclose(
        reproduced,
        observed[name],
        atol=1e-10,
        rtol=1e-10
    )

    values = np.empty(
        REPLICATES,
        dtype=np.float64
    )

    for index, multiplicity in enumerate(
        counts
    ):

        values[index] = weighted_ap(
            prepared,
            multiplicity
        )

        if (index + 1) % 1000 == 0:

            print(
                name,
                "| Bootstrap:",
                index + 1,
                "/",
                REPLICATES,
                flush=True
            )

    assert np.isfinite(values).all()

    bootstrap[name] = values

    print(
        "[PASS]",
        name,
        "| Independent AP:",
        round(observed[name], 6),
        flush=True
    )

pd.DataFrame(bootstrap).to_csv(
    OUT / "bootstrap_ap_distributions.csv.gz",
    index=False,
    compression="gzip"
)

print("===== V4 PAIRED PERFORMANCE DIFFERENCES =====")

references = [
    name for name in models

    if name not in [
        "proposed_v4_raw",
        "proposed_v4"
    ]
]

secondary_count = len(references) - 1

prediction_rows = []

for reference in references:

    differences = (
        bootstrap[primary]
        - bootstrap[reference]
    )

    primary_comparison = reference == baseline

    alpha = (
        0.05
        if primary_comparison
        else 0.05 / secondary_count
    )

    lower, upper = np.quantile(
        differences,
        [alpha / 2, 1 - alpha / 2]
    )

    difference = (
        observed[primary]
        - observed[reference]
    )

    prediction_rows.append({
        "proposed": primary,
        "reference": reference,
        "proposed_ap": observed[primary],
        "reference_ap": observed[reference],
        "difference_ap": difference,
        "difference_percentage_points":
            100 * difference,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "confidence_level": 1 - alpha,
        "comparison_scope":
            "primary" if primary_comparison
            else "exploratory_bonferroni_adjusted",
        "interval_excludes_zero":
            bool(lower > 0 or upper < 0),
        "positive_interval":
            bool(lower > 0),
        "independent_parents": 30,
        "bootstrap_replicates": REPLICATES
    })

prediction_stats = pd.DataFrame(
    prediction_rows
)

prediction_stats.to_csv(
    OUT / "paired_prediction_statistics.csv",
    index=False
)

print(
    prediction_stats[[
        "reference",
        "proposed_ap",
        "reference_ap",
        "difference_percentage_points",
        "ci_lower",
        "ci_upper",
        "comparison_scope"
    ]].round(6).to_string(index=False)
)

print("===== OBSERVABLE-ALIGNED SENSITIVITY ANALYSIS =====")

mask = pred["observable_aligned"].astype(bool).to_numpy()

assert mask.any()

aligned_results = {}

for name in [primary, baseline]:

    p = pred[name].to_numpy()[mask]

    prepared = prepare_ap(
        y[mask],
        p,
        groups[mask]
    )

    values = []

    for multiplicity in counts:

        values.append(
            weighted_ap(
                prepared,
                multiplicity
            )
        )

    aligned_results[name] = np.asarray(values)

aligned_difference = (
    aligned_results[primary]
    - aligned_results[baseline]
)

valid = np.isfinite(aligned_difference)

assert valid.sum() >= 4950

aligned_report = {
    "matched_targets": int(mask.sum()),
    "positive_rate": float(y[mask].mean()),
    "v4_ap": float(
        average_precision_score(
            y[mask],
            pred.loc[mask, primary]
        )
    ),
    "baseline_ap": float(
        average_precision_score(
            y[mask],
            pred.loc[mask, baseline]
        )
    ),
    "ci_lower": float(
        np.quantile(
            aligned_difference[valid], 0.025
        )
    ),
    "ci_upper": float(
        np.quantile(
            aligned_difference[valid], 0.975
        )
    ),
    "valid_replicates": int(valid.sum()),
    "scope": "exploratory_sensitivity_analysis"
}

(OUT / "observable_aligned_analysis.json").write_text(
    json.dumps(aligned_report, indent=4)
)

print(json.dumps(aligned_report, indent=4))

print("===== FAULT FAMILY PERFORMANCE =====")

family_rows = []

for family, group in pred.groupby(
    "fault_family"
):

    target = group["target"].to_numpy()

    assert len(np.unique(target)) == 2

    for name in models:

        family_rows.append({
            "fault_family": family,
            "model": name,
            "independent_parents":
                group["parent_episode_id"].nunique(),
            "targets": len(group),
            "positive_rate": target.mean(),
            "average_precision":
                average_precision_score(
                    target,
                    group[name]
                )
        })

family_table = pd.DataFrame(family_rows)

family_table.to_csv(
    OUT / "fault_family_comparison.csv",
    index=False
)

family_pivot = family_table.pivot(
    index="fault_family",
    columns="model",
    values="average_precision"
)

print(family_pivot.round(5).to_string())

print("===== OFFLINE RECOVERY COMPARISON =====")

recovery = pd.read_csv(
    SOURCE / "episode_recovery_results.csv"
)

assert len(recovery) == 480

assert not recovery.duplicated([
    "episode_id", "policy"
]).any()

assert recovery["parent_episode_id"].nunique() == 30

policy_names = [
    "short_history",
    "proposed_v1",
    "proposed_v3",
    "proposed_v4"
]

assert set(recovery["policy"]) == set(policy_names)

recovery["cost"] = (
    5 * recovery["unsafe"]
    + 20 * recovery["premature"]
    + 0.1 * recovery["withheld"]
)

totals = recovery.groupby([
    "policy",
    "parent_episode_id"
])[[
    "frames",
    "unsafe",
    "withheld",
    "premature",
    "evaluable",
    "normal_frames",
    "fallback_frames",
    "cost"
]].sum()

assert len(totals) == 120

def sampled_metrics(policy):

    table = totals.loc[policy].reindex(
        parents
    )

    assert not table.isna().any().any()

    assert table["frames"].eq(4800).all()

    result = {}

    for column in [
        "unsafe",
        "withheld",
        "premature",
        "cost"
    ]:

        result[column] = (
            counts @ table[column].to_numpy()
        ) / 30

    for numerator, denominator, name in [
        ("normal_frames", "frames", "normal_rate"),
        ("fallback_frames", "frames", "fallback_rate"),
        ("premature", "evaluable", "premature_rate")
    ]:

        num = counts @ table[numerator].to_numpy()

        den = counts @ table[denominator].to_numpy()

        result[name] = np.divide(
            num,
            den,
            out=np.full(
                REPLICATES,
                np.nan
            ),
            where=den > 0
        )

    return result

sampled = {
    policy: sampled_metrics(policy)
    for policy in policy_names
}

recovery_stats = []

for reference in policy_names[:-1]:

    for metric in sampled["proposed_v4"]:

        difference = (
            sampled["proposed_v4"][metric]
            - sampled[reference][metric]
        )

        finite = difference[
            np.isfinite(difference)
        ]

        if len(finite) == 0:
            continue

        lower, upper = np.quantile(
            finite,
            [0.025, 0.975]
        )

        recovery_stats.append({
            "proposed": "proposed_v4",
            "reference": reference,
            "metric": metric,
            "bootstrap_mean_difference":
                float(finite.mean()),
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "valid_bootstrap_replicates":
                len(finite),
            "scope": "exploratory_offline_replay"
        })

recovery_table = pd.DataFrame(
    recovery_stats
)

recovery_table.to_csv(
    OUT / "paired_recovery_statistics.csv",
    index=False
)

print(
    pd.read_csv(
        SOURCE / "recovery_comparison.csv"
    ).round(5).to_string(index=False)
)

print("===== FINAL PRIMARY RESEARCH CONCLUSION =====")

result = prediction_stats[
    prediction_stats["reference"] == baseline
].iloc[0]

if result["ci_lower"] > 0:

    conclusion = (
        "Independent improvement supported "
        "by the paired 95% bootstrap interval"
    )

elif result["ci_upper"] < 0:

    conclusion = (
        "V4 underperforms the primary baseline "
        "on this independent benchmark"
    )

else:

    conclusion = (
        "Independent superiority not established; "
        "the paired interval includes zero"
    )

for name, expected in source_hashes.items():

    assert sha(SOURCE / name) == expected

verify_hashes(freeze["model_artifacts"])
verify_hashes(freeze["input_hashes"])

print("[PASS] Original evaluation evidence unchanged")
print("[PASS] Frozen models unchanged")

report = {
    "completed_implementation_step": 73,
    "independent_parents": 30,
    "derived_fault_episodes": 120,
    "matched_prediction_targets": len(pred),
    "positive_target_rate": float(y.mean()),
    "bootstrap_replicates": REPLICATES,
    "bootstrap_unit": "independent_parent_episode",
    "primary_proposed_model": primary,
    "primary_baseline": baseline,
    "v4_average_precision": float(
        result["proposed_ap"]
    ),
    "baseline_average_precision": float(
        result["reference_ap"]
    ),
    "improvement_percentage_points": float(
        result["difference_percentage_points"]
    ),
    "difference_ci_lower": float(
        result["ci_lower"]
    ),
    "difference_ci_upper": float(
        result["ci_upper"]
    ),
    "independent_superiority_supported":
        bool(result["ci_lower"] > 0),
    "primary_conclusion": conclusion,
    "secondary_comparisons":
        "Exploratory Bonferroni-adjusted intervals",
    "recovery_scope":
        "Offline replay, exploratory intervals",
    "model_retraining_performed": False,
    "test_based_model_selection": False,
    "original_evidence_unchanged": True,
    "real_world_safety_certified": False,
    "execution_seconds":
        round(time.perf_counter() - started, 2),
    "all_statistical_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

(OUT / "source_hashes.json").write_text(
    json.dumps(source_hashes, indent=4)
)

print(json.dumps(report, indent=4))

print("=" * 65)
print("STEP 73 COMPLETED SUCCESSFULLY")
print("=" * 65)
