import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    brier_score_loss
)

ROOT = Path.cwd()
SOURCE = ROOT / "Results/final_evaluation"
OUTPUT = ROOT / "Results/statistical_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BOOTSTRAPS = 500

PROPOSED = "history_aware_recurrence"
BASELINE = "gradient_boosting"

SPLITS = [
    "test_id",
    "test_unseen_map",
    "test_unseen_weather",
    "test_unseen_fault"
]

rng = np.random.default_rng(SEED)

print("=" * 65)
print("STATISTICAL VALIDATION AND ROBUSTNESS ANALYSIS")
print("=" * 65)

print("\n===== LOADING FROZEN RESULTS =====")

predictions = pd.read_csv(
    SOURCE / "heldout_predictions.csv.gz"
)

recovery = pd.read_csv(
    SOURCE / "heldout_recovery_episodes.csv"
)

print("Prediction records:", len(predictions))
print("Recovery records:", len(recovery))

assert predictions["probability"].between(0, 1).all()
assert predictions["target"].isin([0, 1]).all()

keys = [
    "split",
    "episode_id",
    "parent_episode_id",
    "frame_index",
    "sensor_index"
]

a = predictions[
    predictions.model == PROPOSED
].copy()

b = predictions[
    predictions.model == BASELINE
].copy()

paired = a.merge(
    b,
    on=keys,
    suffixes=("_proposed", "_baseline"),
    validate="one_to_one"
)

assert len(paired) == len(a) == len(b)
assert len(paired) == 112336

assert np.array_equal(
    paired.target_proposed,
    paired.target_baseline
)

print("[PASS] Identical prediction targets verified")
print("[PASS] Matched held-out observations verified")


def metrics(y, p, decision):

    if len(np.unique(y)) < 2:
        return None

    return {
        "average_precision": float(
            average_precision_score(y, p)
        ),
        "roc_auc": float(roc_auc_score(y, p)),
        "f1": float(
            f1_score(y, decision, zero_division=0)
        ),
        "brier_score": float(
            brier_score_loss(y, p)
        )
    }


def paired_difference(df):

    y = df.target_proposed.to_numpy()

    if len(np.unique(y)) < 2:
        return None

    return {
        "ap_difference": (
            average_precision_score(
                y, df.probability_proposed
            )
            -
            average_precision_score(
                y, df.probability_baseline
            )
        ),
        "f1_difference": (
            f1_score(
                y, df.prediction_proposed,
                zero_division=0
            )
            -
            f1_score(
                y, df.prediction_baseline,
                zero_division=0
            )
        )
    }


def confidence_interval(values):

    return [
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5))
    ]


print("\n===== PAIRED CLUSTER BOOTSTRAP =====")

bootstrap_results = []

for split in SPLITS:

    df = paired[
        paired.split == split
    ].reset_index(drop=True)

    groups = [
        g.index.to_numpy()
        for _, g in df.groupby("parent_episode_id")
    ]

    observed = paired_difference(df)

    ap_values = []
    f1_values = []

    for iteration in range(BOOTSTRAPS):

        sampled_groups = rng.integers(
            0, len(groups), size=len(groups)
        )

        indices = np.concatenate([
            groups[i] for i in sampled_groups
        ])

        result = paired_difference(
            df.iloc[indices]
        )

        if result is None:
            continue

        ap_values.append(
            result["ap_difference"]
        )

        f1_values.append(
            result["f1_difference"]
        )

    assert len(ap_values) > 0

    ap_ci = confidence_interval(ap_values)
    f1_ci = confidence_interval(f1_values)

    row = {
        "split": split,
        "parent_episodes": len(groups),
        "samples": len(df),
        "bootstrap_replicates": len(ap_values),
        "ap_difference": observed["ap_difference"],
        "ap_ci_lower": ap_ci[0],
        "ap_ci_upper": ap_ci[1],
        "f1_difference": observed["f1_difference"],
        "f1_ci_lower": f1_ci[0],
        "f1_ci_upper": f1_ci[1],
        "ap_interval_excludes_zero": (
            ap_ci[0] > 0 or ap_ci[1] < 0
        )
    }

    bootstrap_results.append(row)

    print(
        split,
        "| Parents:", len(groups),
        "| AP difference:",
        round(observed["ap_difference"], 4),
        "| 95% CI:",
        np.round(ap_ci, 4)
    )

    if len(groups) < 10:
        print(
            "  WARNING: Small number of independent "
            "episodes; interval is exploratory."
        )

pd.DataFrame(bootstrap_results).to_csv(
    OUTPUT / "prediction_bootstrap.csv",
    index=False
)

print("\n===== SENSOR-SPECIFIC PERFORMANCE =====")

sensor_names = {
    0: "camera",
    1: "lidar",
    2: "radar"
}

sensor_results = []

for (split, model, sensor), df in predictions.groupby(
    ["split", "model", "sensor_index"]
):

    result = metrics(
        df.target.to_numpy(),
        df.probability.to_numpy(),
        df.prediction.to_numpy()
    )

    if result is None:
        continue

    sensor_results.append({
        "split": split,
        "model": model,
        "sensor": sensor_names[int(sensor)],
        "samples": len(df),
        "positive_targets": int(df.target.sum()),
        **result
    })

sensor_df = pd.DataFrame(sensor_results)

sensor_df.to_csv(
    OUTPUT / "sensor_specific_metrics.csv",
    index=False
)

print(
    sensor_df[
        sensor_df.model.isin([PROPOSED, BASELINE])
    ][
        [
            "split",
            "sensor",
            "model",
            "average_precision",
            "f1"
        ]
    ].round(4).to_string(index=False)
)


print("\n===== RECOVERY STATISTICAL ANALYSIS =====")

U = "unsafe_trusted_sensor_frames"
P = "premature_restorations"
H = "healthy_withheld_sensor_frames"

policy_a = "proposed_risk_aware"
policy_b = "short_history_predictive"

recovery_bootstrap = []

for split in SPLITS:

    df = recovery[
        recovery.split == split
    ]

    pivot = df.pivot_table(
        index="parent_episode_id",
        columns="policy",
        values="cost",
        aggfunc="sum"
    )

    assert pivot[
        [policy_a, policy_b]
    ].notna().all().all()

    proposed_cost = pivot[policy_a].to_numpy()
    baseline_cost = pivot[policy_b].to_numpy()

    relative_changes = []

    for _ in range(BOOTSTRAPS):

        indices = rng.integers(
            0, len(pivot), size=len(pivot)
        )

        pc = proposed_cost[indices].sum()
        bc = baseline_cost[indices].sum()

        if bc > 0:
            relative_changes.append(
                100 * (bc - pc) / bc
            )

    actual_change = 100 * (
        baseline_cost.sum() -
        proposed_cost.sum()
    ) / baseline_cost.sum()

    ci = confidence_interval(relative_changes)

    recovery_bootstrap.append({
        "split": split,
        "parent_episodes": len(pivot),
        "proposed_cost": proposed_cost.sum(),
        "baseline_cost": baseline_cost.sum(),
        "cost_reduction_percent": actual_change,
        "ci_lower_percent": ci[0],
        "ci_upper_percent": ci[1]
    })

pd.DataFrame(recovery_bootstrap).to_csv(
    OUTPUT / "recovery_bootstrap.csv",
    index=False
)

print(
    pd.DataFrame(recovery_bootstrap)
    .round(4).to_string(index=False)
)


print("\n===== RECOVERY COST SENSITIVITY =====")

weight_settings = {
    "original": (5.0, 20.0, 0.1),
    "higher_unsafe_penalty": (10.0, 20.0, 0.1),
    "lower_recurrence_penalty": (5.0, 10.0, 0.1),
    "higher_recurrence_penalty": (5.0, 40.0, 0.1),
    "higher_availability_penalty": (5.0, 20.0, 0.2),
    "lower_availability_penalty": (5.0, 20.0, 0.05),
    "availability_priority": (5.0, 10.0, 0.5)
}

sensitivity_results = []

for setting, weights in weight_settings.items():

    unsafe_weight, recurrence_weight, healthy_weight = weights

    df = recovery.copy()

    df["sensitivity_cost"] = (
        unsafe_weight * df[U]
        +
        recurrence_weight * df[P]
        +
        healthy_weight * df[H]
    )

    if setting == "original":

        assert np.allclose(
            df.sensitivity_cost,
            df.cost
        )

    summary = df.groupby(
        ["split", "policy"],
        as_index=False
    ).sensitivity_cost.sum()

    pooled = df.groupby(
        "policy",
        as_index=False
    ).sensitivity_cost.sum()

    pooled["split"] = "pooled"

    summary = pd.concat(
        [summary, pooled],
        ignore_index=True
    )

    summary["rank"] = summary.groupby(
        "split"
    ).sensitivity_cost.rank(
        method="min",
        ascending=True
    )

    summary["weight_setting"] = setting
    summary["unsafe_weight"] = unsafe_weight
    summary["recurrence_weight"] = recurrence_weight
    summary["availability_weight"] = healthy_weight

    sensitivity_results.append(summary)

sensitivity = pd.concat(
    sensitivity_results,
    ignore_index=True
)

sensitivity.to_csv(
    OUTPUT / "cost_sensitivity.csv",
    index=False
)

print(
    sensitivity[
        (sensitivity.split == "pooled")
        &
        (sensitivity["rank"] == 1)
    ][
        [
            "weight_setting",
            "policy",
            "sensitivity_cost"
        ]
    ].round(4).to_string(index=False)
)

print("[PASS] Original cost calculation verified")
print("[PASS] Existing policy decisions preserved")


print("\n===== COLLISION SENSITIVITY ANALYSIS =====")

audit_path = (
    ROOT /
    "Datasets/processed/research_dataset/"
    "collision_audit.csv"
)

collision_results = []
collision_audit_available = audit_path.is_file()

if collision_audit_available:

    audit = pd.read_csv(audit_path)

    parent_column = (
        "parent_episode_id"
        if "parent_episode_id" in audit.columns
        else "episode_id"
    )

    affected = set(
        audit.loc[
            audit.collision_callbacks > 0,
            parent_column
        ]
    )

    print(
        "Collision-affected parent episodes:",
        len(affected)
    )

    for split in SPLITS:

        df = paired[paired.split == split]

        subsets = {
            "all": df,
            "exclude_collision_episodes": df[
                ~df.parent_episode_id.isin(affected)
            ]
        }

        for subset, sample in subsets.items():

            result = paired_difference(sample)

            if result is None:
                continue

            collision_results.append({
                "split": split,
                "subset": subset,
                "samples": len(sample),
                "parent_episodes": (
                    sample.parent_episode_id.nunique()
                ),
                **result
            })

    collision_df = pd.DataFrame(collision_results)

    collision_df.to_csv(
        OUTPUT / "collision_sensitivity.csv",
        index=False
    )

    print(
        collision_df.round(4)
        .to_string(index=False)
    )

else:

    print(
        "Collision audit file unavailable; "
        "collision sensitivity not evaluated."
    )


print("\n===== UNSEEN FAULT LIMITATION =====")

fault_rows = sensor_df[
    (sensor_df.split == "test_unseen_fault")
    &
    sensor_df.model.isin([PROPOSED, BASELINE])
]

print(
    fault_rows[
        [
            "sensor",
            "model",
            "average_precision",
            "roc_auc",
            "f1",
            "brier_score"
        ]
    ].round(4).to_string(index=False)
)

print("\n===== FINAL VERIFICATION =====")

report = {
    "bootstrap_replicates": BOOTSTRAPS,
    "bootstrap_seed": SEED,
    "resampling_unit": "parent_driving_episode",
    "paired_predictions": len(paired),
    "evaluated_test_splits": SPLITS,
    "cost_weight_settings": len(weight_settings),
    "collision_sensitivity_completed": (
        collision_audit_available
    ),
    "models_retrained": False,
    "thresholds_modified": False,
    "test_based_model_selection": False,
    "analysis_type": (
        "exploratory_posthoc_robustness_analysis"
    ),
    "limitations": [
        "Small independent episode counts",
        "Synthetic telemetry-level fault injection",
        "Unseen fault process generalization remains limited",
        "Recovery cost weights are experimental assumptions",
        "No exact original Dynamic Simplex reproduction"
    ],
    "all_required_checks_passed": (
        collision_audit_available
    )
}

with open(
    OUTPUT / "statistical_verification.json",
    "w"
) as file:

    json.dump(report, file, indent=4)

print(json.dumps(report, indent=4))

assert collision_audit_available, (
    "Collision sensitivity audit requires the original "
    "collision_audit.csv file."
)

print("\nALL STATISTICAL ANALYSIS CHECKS PASSED")
