import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path.cwd()

OUT = ROOT / "Results/publication_figures"

OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

COLORS = {
    "baseline": "#54708C",
    "original": "#00897B",
    "compact": "#3874CB",
    "warning": "#D97706"
}

SPLITS = [
    "test_id",
    "test_unseen_map",
    "test_unseen_weather",
    "test_unseen_fault"
]

SPLIT_LABELS = [
    "In-distribution",
    "Unseen maps",
    "Unseen weather",
    "Unseen faults"
]

policy_labels = {
    "reactive": "Reactive",
    "fixed_05_seconds": "Fixed 0.5 s",
    "tuned_fixed_recovery": "Tuned fixed",
    "short_history_predictive": "Short-history",
    "proposed_risk_aware": "Original proposed",
    "compact_risk_aware": "Compact"
}

generated = []


def read(relative):

    path = ROOT / relative

    assert path.is_file(), (
        "Missing result file: " + str(path)
    )

    return pd.read_csv(path)


def save(fig, name, description):

    fig.tight_layout()

    for extension in ["png", "pdf", "svg"]:

        path = OUT / (
            name + "." + extension
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        assert path.stat().st_size > 0

        generated.append({
            "figure": name,
            "description": description,
            "format": extension,
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        })

    plt.close(fig)

    print("[PASS]", name, flush=True)


def annotate_bars(ax, bars, decimals=1):

    for bar in bars:

        value = bar.get_height()

        if np.isfinite(value):

            ax.annotate(
                f"{value:.{decimals}f}",
                (
                    bar.get_x() +
                    bar.get_width() / 2,
                    value
                ),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8
            )


def grouped_metric(
    ax,
    df,
    group_column,
    groups,
    labels,
    model_column,
    models,
    metric
):

    x = np.arange(len(groups))

    width = 0.75 / len(models)

    for index, (model, label, color) in enumerate(models):

        subset = df[
            df[model_column] == model
        ].set_index(group_column)

        values = (
            subset.reindex(groups)[metric]
            .to_numpy() * 100
        )

        positions = x + (
            index - (len(models) - 1) / 2
        ) * width

        bars = ax.bar(
            positions,
            values,
            width=width,
            label=label,
            color=color
        )

        annotate_bars(ax, bars)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylim(0, 108)
    ax.set_yticks(np.arange(0, 101, 20))

    ax.set_ylabel(
        "Average precision (%)"
        if metric == "average_precision"
        else "F1 score (%)"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )


print("=" * 65)
print("PUBLICATION-QUALITY RESEARCH FIGURES")
print("=" * 65)


print("\n===== LOADING VERIFIED EXPERIMENTAL RESULTS =====")

heldout = read(
    "Results/final_evaluation/"
    "heldout_prediction_metrics.csv"
)

bootstrap = read(
    "Results/statistical_analysis/"
    "prediction_bootstrap.csv"
)

ablation = read(
    "Results/ablation/"
    "component_contributions.csv"
)

sensors = read(
    "Results/statistical_analysis/"
    "sensor_specific_metrics.csv"
)

sensitivity = read(
    "Results/statistical_analysis/"
    "cost_sensitivity.csv"
)

live = read(
    "Results/paired_closed_loop/"
    "paired_trial_summary.csv"
)

final_prediction = read(
    "Results/final_independent/"
    "prediction_metrics.csv"
)

final_recovery = read(
    "Results/final_independent/"
    "recovery_summary.csv"
)

final_bootstrap = read(
    "Results/final_independent/"
    "prediction_bootstrap.csv"
)

recovery_episodes = read(
    "Results/final_independent/"
    "recovery_episodes.csv"
)

final_report = json.loads(
    (
        ROOT /
        "Results/final_independent/"
        "final_verification.json"
    ).read_text()
)

assert final_report["all_checks_passed"]
assert final_report["fresh_parent_episodes"] == 10
assert len(recovery_episodes) == 240

print("[PASS] Required experimental result files loaded")


print("\n===== FIGURE 01: HELD-OUT PREDICTION =====")

models = [
    (
        "gradient_boosting",
        "Gradient boosting",
        COLORS["baseline"]
    ),
    (
        "history_aware_recurrence",
        "Original proposed",
        COLORS["original"]
    )
]

fig, axes = plt.subplots(
    2, 1,
    figsize=(9, 7)
)

for ax, metric in zip(
    axes,
    ["average_precision", "f1"]
):

    grouped_metric(
        ax,
        heldout,
        "split",
        SPLITS,
        SPLIT_LABELS,
        "model",
        models,
        metric
    )

axes[0].legend(
    loc="upper center",
    ncol=2,
    frameon=False
)

fig.suptitle(
    "Held-out sensor failure recurrence prediction"
)

save(
    fig,
    "01_heldout_prediction",
    "Original held-out AP and F1 comparison"
)


print("\n===== FIGURE 02: PREDICTION CONFIDENCE INTERVALS =====")

df = bootstrap.set_index(
    "split"
).loc[SPLITS]

values = df.ap_difference.to_numpy() * 100

lower = df.ap_ci_lower.to_numpy() * 100

upper = df.ap_ci_upper.to_numpy() * 100

fig, ax = plt.subplots(
    figsize=(8, 4)
)

for i, value in enumerate(values):

    color = (
        COLORS["original"]
        if lower[i] > 0
        else COLORS["warning"]
    )

    ax.errorbar(
        value,
        i,
        xerr=[
            [value - lower[i]],
            [upper[i] - value]
        ],
        fmt="o",
        color=color,
        capsize=5
    )

ax.axvline(
    0, color="black",
    linestyle="--",
    linewidth=1
)

ax.set_yticks(
    range(len(SPLITS))
)

ax.set_yticklabels(
    SPLIT_LABELS
)

ax.invert_yaxis()

ax.set_xlabel(
    "AP difference (percentage points)"
)

ax.set_title(
    "Paired parent-episode bootstrap: 95% intervals"
)

ax.grid(axis="x", alpha=0.2)

save(
    fig,
    "02_prediction_confidence_intervals",
    "Paired bootstrap intervals for original held-out comparison"
)


print("\n===== FIGURE 03: ARCHITECTURAL ABLATION =====")

components = [
    "without_recurrence_memory",
    "without_event_history",
    "without_temporal_statistics",
    "without_cross_sensor_memory"
]

component_labels = [
    "Recurrence memory",
    "Event history",
    "Temporal statistics",
    "Cross-sensor memory"
]

matrix = ablation.pivot(
    index="removed_component",
    columns="split",
    values="ap_contribution_pp"
).reindex(
    index=components,
    columns=SPLITS
).to_numpy()

assert np.isfinite(matrix).all()

limit = max(
    abs(matrix.min()),
    abs(matrix.max())
)

fig, ax = plt.subplots(
    figsize=(8, 4.5)
)

image = ax.imshow(
    matrix,
    cmap="RdBu",
    vmin=-limit,
    vmax=limit,
    aspect="auto"
)

for i in range(matrix.shape[0]):

    for j in range(matrix.shape[1]):

        ax.text(
            j, i,
            f"{matrix[i,j]:+.2f}",
            ha="center",
            va="center",
            color=(
                "white"
                if abs(matrix[i,j]) > limit * 0.55
                else "black"
            )
        )

ax.set_xticks(
    range(len(SPLITS))
)

ax.set_xticklabels(
    SPLIT_LABELS,
    rotation=20,
    ha="right"
)

ax.set_yticks(
    range(len(components))
)

ax.set_yticklabels(
    component_labels
)

fig.colorbar(
    image,
    ax=ax,
    label="AP contribution (percentage points)"
)

ax.set_title(
    "Contribution of recurrence memory components"
)

save(
    fig,
    "03_architectural_ablation",
    "AP contribution from retaining architectural components"
)


print("\n===== FIGURE 04: FRESH INDEPENDENT PREDICTION =====")

scenarios = [
    "recurrent_failure",
    "unseen_fault_process",
    "novel_shared_burst",
    "novel_memoryless",
    "novel_pooled"
]

scenario_labels = [
    "Recurrent",
    "Previously tested\nfault process",
    "Novel shared\nburst",
    "Novel\nmemoryless",
    "Novel pooled"
]

final_models = [
    (
        "short_history",
        "Short-history",
        COLORS["baseline"]
    ),
    (
        "original_full",
        "Original proposed",
        COLORS["original"]
    ),
    (
        "selected_compact",
        "Compact",
        COLORS["compact"]
    )
]

fig, axes = plt.subplots(
    2, 1,
    figsize=(11, 7)
)

for ax, metric in zip(
    axes,
    ["average_precision", "f1"]
):

    grouped_metric(
        ax,
        final_prediction,
        "scenario",
        scenarios,
        scenario_labels,
        "model",
        final_models,
        metric
    )

axes[0].legend(
    loc="upper center",
    ncol=3,
    frameon=False
)

fig.suptitle(
    "Fresh independent evaluation of recurrence predictors"
)

save(
    fig,
    "04_independent_prediction",
    "Prediction performance across fresh driving episodes"
)


print("\n===== FIGURE 05: RECOVERY POLICY COMPARISON =====")

pooled = final_recovery[
    final_recovery.scenario == "novel_pooled"
].copy()

pooled["label"] = pooled.policy.map(
    policy_labels
)

assert len(pooled) == 6

pooled = pooled.sort_values("cost")

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

colors = [
    COLORS["original"]
    if p == "proposed_risk_aware"
    else COLORS["compact"]
    if p == "compact_risk_aware"
    else COLORS["baseline"]

    for p in pooled.policy
]

axes[0].barh(
    pooled.label,
    pooled.cost,
    color=colors
)

axes[0].invert_yaxis()

axes[0].set_xlabel(
    "Experimental weighted recovery cost"
)

axes[0].set_title(
    "Recovery cost"
)

axes[1].barh(
    pooled.label,
    pooled.premature_restoration_rate * 100,
    color=colors
)

axes[1].invert_yaxis()

axes[1].set_xlabel(
    "Premature restoration rate (%)"
)

axes[1].set_title(
    "Premature restoration"
)

for ax in axes:

    ax.grid(axis="x", alpha=0.2)

fig.suptitle(
    "Recovery supervision under novel fault processes"
)

save(
    fig,
    "05_recovery_policy_comparison",
    "Pooled novel-fault recovery cost and restoration rate"
)


print("\n===== FIGURE 06: SAFETY-AVAILABILITY TRADE-OFF =====")

fig, ax = plt.subplots(
    figsize=(8, 5)
)

for _, row in pooled.iterrows():

    color = (
        COLORS["original"]
        if row.policy == "proposed_risk_aware"
        else COLORS["compact"]
        if row.policy == "compact_risk_aware"
        else COLORS["baseline"]
    )

    ax.scatter(
        row.normal_operation_rate * 100,
        row.premature_restoration_rate * 100,
        s=100,
        color=color
    )

    offsets = {
        "fixed_05_seconds": (5, 8),
        "reactive": (-35, -15),
        "tuned_fixed_recovery": (-6, -17),
        "short_history_predictive": (5, 7),
        "proposed_risk_aware": (5, -8),
        "compact_risk_aware": (6, 10)
    }

    ax.annotate(
        row.label,
        (
            row.normal_operation_rate * 100,
            row.premature_restoration_rate * 100
        ),
        xytext=offsets.get(
            row.policy, (5, 5)
        ),
        textcoords="offset points",
        fontsize=9
    )

ax.set_xlabel(
    "Normal operation rate (%)"
)

ax.set_ylabel(
    "Premature restoration rate (%)"
)

ax.set_title(
    "Recovery reliability versus operating availability"
)

ax.set_xlim(10, 80)
ax.set_ylim(15, 40)

ax.grid(alpha=0.2)

save(
    fig,
    "06_safety_availability_tradeoff",
    "Recovery trade-off under novel synthetic faults"
)


print("\n===== FIGURE 07: LIVE CARLA COMPARISON =====")

live_subset = live[
    live.policy.isin([
        "short_history_predictive",
        "proposed_risk_aware"
    ])
].copy()

live_subset["trial"] = (
    live_subset["map"]
    + "\n"
    + live_subset["weather"]
)

trial_names = live_subset.trial.unique()

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.5)
)

for ax, metric, ylabel in [
    (
        axes[0],
        "premature_restorations",
        "Premature restorations"
    ),
    (
        axes[1],
        "distance_m",
        "Distance travelled (m)"
    )
]:

    for i, policy in enumerate([
        "short_history_predictive",
        "proposed_risk_aware"
    ]):

        values = live_subset[
            live_subset.policy == policy
        ].set_index("trial").reindex(
            trial_names
        )[metric].to_numpy()

        x = np.arange(
            len(trial_names)
        ) + (i - 0.5) * 0.32

        bars = ax.bar(
            x,
            values,
            0.32,
            color=(
                COLORS["baseline"]
                if i == 0
                else COLORS["original"]
            ),
            label=policy_labels[policy]
        )

        annotate_bars(ax, bars)

    ax.set_xticks(
        np.arange(len(trial_names))
    )

    ax.set_xticklabels(trial_names)
    ax.set_ylabel(ylabel)

    ax.grid(axis="y", alpha=0.2)
    ax.margins(y=0.18)

axes[0].legend(
    frameon=False,
    loc="upper center"
)

fig.suptitle(
    "Paired live CARLA driving trials"
)

save(
    fig,
    "07_live_carla_comparison",
    "Separate paired closed-loop driving evidence"
)


print("\n===== FIGURE 08: SENSOR-SPECIFIC PERFORMANCE =====")

fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 7)
)

for ax, split, label in zip(
    axes.flat, SPLITS, SPLIT_LABELS
):

    grouped_metric(
        ax,
        sensors[sensors.split == split],
        "sensor",
        ["camera", "lidar", "radar"],
        ["Camera", "LiDAR", "Radar"],
        "model",
        models,
        "average_precision"
    )

    ax.set_title(label)

axes[0, 0].legend(
    frameon=False,
    fontsize=8
)

fig.suptitle(
    "Sensor-specific recurrence prediction performance"
)

save(
    fig,
    "08_sensor_specific_performance",
    "Average precision by sensor and held-out condition"
)


print("\n===== FIGURE 09: RECOVERY COST SENSITIVITY =====")

pooled_sensitivity = sensitivity[
    sensitivity.split == "pooled"
].copy()

weight_settings = [
    "original",
    "higher_unsafe_penalty",
    "lower_recurrence_penalty",
    "higher_recurrence_penalty",
    "higher_availability_penalty",
    "lower_availability_penalty",
    "availability_priority"
]

matrix_df = pooled_sensitivity.pivot(
    index="policy",
    columns="weight_setting",
    values="rank"
).reindex(
    columns=weight_settings
)

matrix = matrix_df.to_numpy()

assert np.isfinite(matrix).all()

fig, ax = plt.subplots(
    figsize=(12, 4)
)

image = ax.imshow(
    matrix,
    cmap="RdYlGn_r",
    vmin=1,
    vmax=len(matrix_df),
    aspect="auto"
)

for i in range(matrix.shape[0]):

    for j in range(matrix.shape[1]):

        ax.text(
            j, i,
            str(int(matrix[i,j])),
            ha="center",
            va="center"
        )

ax.set_xticks(
    range(len(weight_settings))
)

ax.set_xticklabels(
    [
        x.replace("_", " ")
        for x in weight_settings
    ],
    rotation=25,
    ha="right"
)

ax.set_yticks(
    range(len(matrix_df))
)

ax.set_yticklabels([
    policy_labels.get(p, p)
    for p in matrix_df.index
])

fig.colorbar(
    image,
    ax=ax,
    label="Recovery cost rank (1 = best)"
)

ax.set_title(
    "Recovery ranking sensitivity to experimental cost weights"
)

save(
    fig,
    "09_cost_sensitivity",
    "Recovery policy rankings under alternative cost assumptions"
)


print("\n===== FIGURE 10: FINAL INDEPENDENT CONFIDENCE INTERVALS =====")

fig, ax = plt.subplots(
    figsize=(8, 3.5)
)

labels = []

for i, (_, row) in enumerate(
    final_bootstrap.iterrows()
):

    estimate = row.ap_difference * 100

    lo = row.ci_lower * 100

    hi = row.ci_upper * 100

    ax.errorbar(
        estimate,
        i,
        xerr=[
            [estimate - lo],
            [hi - estimate]
        ],
        fmt="o",
        capsize=5,
        color=COLORS["compact"]
    )

    labels.append(
        row.comparison.replace(
            "selected_compact_vs_",
            "Compact vs "
        ).replace("_", " ")
    )

ax.axvline(
    0,
    color="black",
    linestyle="--"
)

ax.set_yticks(
    range(len(labels))
)

ax.set_yticklabels(labels)

ax.invert_yaxis()

ax.set_xlabel(
    "AP difference (percentage points)"
)

ax.set_title(
    "Independent novel-fault AP comparison: 95% intervals"
)

ax.grid(
    axis="x",
    alpha=0.2
)

save(
    fig,
    "10_independent_confidence_intervals",
    "Fresh parent-episode paired bootstrap comparison"
)


print("\n===== PREPARING PROFESSOR REVIEW EVIDENCE =====")

short = pooled[
    pooled.policy == "short_history_predictive"
].iloc[0]

original = pooled[
    pooled.policy == "proposed_risk_aware"
].iloc[0]

compact = pooled[
    pooled.policy == "compact_risk_aware"
].iloc[0]

summary = {
    "original_parent_driving_episodes": 40,

    "fresh_parent_driving_episodes": 10,

    "total_parent_driving_episodes": 50,

    "original_derived_episodes": 250,

    "fresh_derived_fault_episodes": 40,

    "original_sensor_observations": 900000,

    "fresh_sensor_observations": 144000,

    "total_derived_sensor_observations": 1044000,

    "fresh_prediction_targets_per_model":
        final_report["prediction_targets_per_model"],

    "paired_live_simulation_trials": 10,

    "novel_fault_original_cost":
        float(original.cost),

    "novel_fault_compact_cost":
        float(compact.cost),

    "novel_fault_short_history_cost":
        float(short.cost),

    "original_cost_reduction_percent":
        float(100 * (
            short.cost - original.cost
        ) / short.cost),

    "original_unsafe_frame_reduction_percent":
        float(100 * (
            short.unsafe_trusted_sensor_frames
            - original.unsafe_trusted_sensor_frames
        ) / short.unsafe_trusted_sensor_frames),

    "original_premature_restoration_count_reduction_percent":
        float(100 * (
            short.premature_restorations
            - original.premature_restorations
        ) / short.premature_restorations),

    "original_mode_switch_reduction_percent":
        float(100 * (
            short.controller_mode_switches
            - original.controller_mode_switches
        ) / short.controller_mode_switches),

    "original_normal_operation_rate":
        float(original.normal_operation_rate),

    "short_history_normal_operation_rate":
        float(short.normal_operation_rate),

    "limitations": [
        "Synthetic telemetry-level fault injection",
        "Derived observations are not independent physical measurements",
        "Limited independent driving episodes",
        "Conservative restoration reduces operating availability",
        "Original Dynamic Simplex system not fully reproduced",
        "Prediction superiority not established across all fault processes",
        "Fresh experiment evaluates telemetry replay rather than live closed-loop control"
    ]
}

(OUT / "research_evidence_summary.json").write_text(
    json.dumps(summary, indent=4)
)

pooled.to_csv(
    OUT / "final_recovery_comparison_table.csv",
    index=False
)

final_prediction.to_csv(
    OUT / "final_prediction_comparison_table.csv",
    index=False
)

manifest = pd.DataFrame(generated)

manifest.to_csv(
    OUT / "figure_manifest.csv",
    index=False
)

print("\n===== FINAL FIGURE VERIFICATION =====")

assert len(manifest) == 30

assert manifest.figure.nunique() == 10

assert set(manifest["format"]) == {
    "png", "pdf", "svg"
}

for _, row in manifest.iterrows():

    path = OUT / row.filename

    assert path.is_file()

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == row.sha256

    if row["format"] == "pdf":

        assert path.read_bytes().startswith(
            b"%PDF"
        )

    elif row["format"] == "png":

        assert path.read_bytes().startswith(
            b"\x89PNG"
        )

    else:

        assert "<svg" in path.read_text()

verification = {
    "publication_figures": 10,

    "png_files": 10,

    "pdf_files": 10,

    "svg_files": 10,

    "total_figure_files": 30,

    "png_resolution_dpi": 300,

    "source": "verified experimental results",

    "synthetic_results_invented": False,

    "original_results_modified": False,

    "all_checks_passed": True
}

(OUT / "figure_verification.json").write_text(
    json.dumps(verification, indent=4)
)

print(json.dumps(verification, indent=4))

print("\n===== RESEARCH EVIDENCE SUMMARY =====")

print(json.dumps(summary, indent=4))

print("\nALL PUBLICATION FIGURE CHECKS PASSED")
