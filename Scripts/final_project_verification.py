import hashlib
import json
import subprocess
import sys
import zipfile

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
    brier_score_loss
)

ROOT = Path.cwd()

DOC = ROOT / "Documentation/final_project"

FIG = ROOT / "Results/publication_figures"

FINAL = ROOT / "Results/final_independent"

DOC.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("FINAL PROJECT INTEGRITY AND REPRODUCIBILITY")
print("=" * 65)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def load_json(path):

    return json.loads(
        Path(path).read_text()
    )


def markdown_table(df):

    headers = [
        str(c) for c in df.columns
    ]

    rows = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(
            ["---"] * len(headers)
        ) + " |"
    ]

    for row in df.itertuples(
        index=False, name=None
    ):

        rows.append(
            "| " +
            " | ".join(
                str(x) for x in row
            ) +
            " |"
        )

    return "\n".join(rows)


print("\n===== EXPERIMENTAL VERIFICATION FILES =====")

required_reports = [
    ROOT /
    "Results/statistical_analysis/statistical_verification.json",

    ROOT /
    "Results/ablation/ablation_verification.json",

    ROOT /
    "Results/robust/robust_model_verification.json",

    FINAL / "final_verification.json",

    FIG / "figure_verification.json"
]

for path in required_reports:

    report = load_json(path)

    verification_key = (
        "all_required_checks_passed"
        if path.name == "statistical_verification.json"
        else "all_checks_passed"
    )

    assert verification_key in report, (
        "Missing verification key: "
        + verification_key
        + " in "
        + str(path)
    )

    assert report[verification_key] is True, (
        "Verification failed: " + str(path)
    )

    print("[PASS]", path.name)


print("\n===== FROZEN MODEL AND CONFIGURATION INTEGRITY =====")

protocol = load_json(
    FINAL / "frozen_protocol.json"
)

for relative, expected in protocol[
    "artifact_hashes"
].items():

    actual = sha256(
        ROOT / relative
    )

    assert actual == expected, (
        "Modified frozen artifact: "
        + relative
    )

print(
    "[PASS] Frozen artifacts:",
    len(protocol["artifact_hashes"])
)

ablation_hashes = load_json(
    ROOT /
    "Results/ablation/frozen_ablation_hashes.json"
)

for name, expected in ablation_hashes.items():

    model_path = (
        ROOT / "Models/ablation"
        / (name + ".joblib")
    )

    assert sha256(model_path) == expected

print("[PASS] All five ablation models preserved")


print("\n===== ORIGINAL BASELINE SOURCE INTEGRITY =====")

baseline = ROOT / "Baselines/Dynamic_Simplex"

expected_commit = (
    "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
)

commit = subprocess.check_output(
    [
        "git", "-C", str(baseline),
        "rev-parse", "HEAD"
    ],
    text=True
).strip()

assert commit == expected_commit

status = subprocess.check_output(
    [
        "git", "-C", str(baseline),
        "status", "--porcelain"
    ],
    text=True
).strip()

baseline_clean = not bool(status)

print("[PASS] Original baseline commit:", commit)

print(
    "Baseline working tree clean:",
    baseline_clean
)

(DOC / "baseline_source_status.txt").write_text(
    "Commit: " + commit +
    "\nWorking tree clean: " +
    str(baseline_clean) +
    "\n" + status
)


print("\n===== DATASET INTEGRITY =====")

original = pd.read_csv(
    ROOT /
    "Datasets/processed/research_dataset/"
    "dataset_manifest.csv"
)

fresh = pd.read_csv(
    FINAL / "dataset_manifest.csv"
)

collection = pd.read_csv(
    FINAL / "collection_summary.csv"
)

assert len(original) == 250
assert len(fresh) == 40
assert len(collection) == 10

assert original.parent_episode_id.nunique() == 40
assert fresh.parent_episode_id.nunique() == 10

assert set(
    original.parent_episode_id
).isdisjoint(
    set(fresh.parent_episode_id)
)

assert original.sensor_observations.sum() == 900000

assert fresh.sensor_observations.sum() == 144000

assert fresh.eligible_targets.sum() == 61907

for _, row in collection.iterrows():

    path = (
        ROOT /
        "Datasets/raw/final_independent"
        / row.episode_id
        / "sensor_telemetry.csv"
    )

    assert sha256(path) == row.csv_sha256

print("[PASS] Original dataset manifest")
print("[PASS] Fresh dataset manifest")
print("[PASS] Independent parent episodes")
print("[PASS] All ten fresh raw telemetry checksums")


print("\n===== RECOMPUTING PREDICTION METRICS =====")

heldout_predictions = pd.read_csv(
    ROOT /
    "Results/final_evaluation/"
    "heldout_predictions.csv.gz"
)

heldout_metrics = pd.read_csv(
    ROOT /
    "Results/final_evaluation/"
    "heldout_prediction_metrics.csv"
)

fresh_predictions = pd.read_csv(
    FINAL / "predictions.csv.gz"
)

fresh_metrics = pd.read_csv(
    FINAL / "prediction_metrics.csv"
)

assert len(heldout_predictions) == 898688

assert len(fresh_predictions) == 61907 * 3


def verify_metrics(df, saved):

    y = df.target.to_numpy()

    p = df.probability.to_numpy()

    d = df.prediction.to_numpy()

    calculated = {
        "average_precision":
            average_precision_score(y, p),

        "roc_auc":
            roc_auc_score(y, p),

        "f1":
            f1_score(y, d),

        "brier_score":
            brier_score_loss(y, p)
    }

    for metric, value in calculated.items():

        assert np.isclose(
            value,
            saved[metric],
            atol=1e-7
        ), (
            "Metric mismatch: " + metric
        )


count = 0

for _, row in heldout_metrics.iterrows():

    df = heldout_predictions[
        (
            heldout_predictions.model ==
            row.model
        )
        &
        (
            heldout_predictions.split ==
            row.split
        )
    ]

    assert len(df) == row.samples

    verify_metrics(df, row)

    count += 1

print(
    "[PASS] Original metric rows:",
    count
)

fresh_count = 0

for _, row in fresh_metrics.iterrows():

    df = fresh_predictions[
        fresh_predictions.model == row.model
    ]

    if row.scenario == "novel_pooled":

        df = df[
            df.scenario.str.startswith("novel_")
        ]

    else:

        df = df[
            df.scenario == row.scenario
        ]

    assert len(df) == row.samples

    verify_metrics(df, row)

    fresh_count += 1

print(
    "[PASS] Fresh independent metric rows:",
    fresh_count
)


print("\n===== RECOVERY COST REPRODUCIBILITY =====")

recovery = pd.read_csv(
    FINAL / "recovery_episodes.csv"
)

assert len(recovery) == 240

calculated_cost = (
    5.0 * recovery.unsafe_trusted_sensor_frames
    +
    20.0 * recovery.premature_restorations
    +
    0.1 * recovery.healthy_withheld_sensor_frames
)

assert np.allclose(
    recovery.cost,
    calculated_cost
)

print("[PASS] All 240 fresh recovery costs reproduced")

pooled = recovery[
    recovery.scenario.str.startswith("novel_")
].groupby("policy")[
    [
        "unsafe_trusted_sensor_frames",
        "healthy_withheld_sensor_frames",
        "premature_restorations",
        "evaluable_restorations",
        "controller_mode_switches",
        "normal_frames",
        "degraded_frames",
        "fallback_frames",
        "cost"
    ]
].sum()

pooled[
    "premature_restoration_rate"
] = (
    pooled.premature_restorations
    /
    pooled.evaluable_restorations
)

pooled["normal_operation_rate"] = (
    pooled.normal_frames
    /
    (
        pooled.normal_frames
        +
        pooled.degraded_frames
        +
        pooled.fallback_frames
    )
)

pooled.reset_index().to_csv(
    DOC / "verified_final_recovery_metrics.csv",
    index=False
)

print("[PASS] Final recovery summary reproduced")


print("\n===== FIGURE INTEGRITY =====")

figure_manifest = pd.read_csv(
    FIG / "figure_manifest.csv"
)

assert len(figure_manifest) == 30

for _, row in figure_manifest.iterrows():

    assert sha256(
        FIG / row.filename
    ) == row.sha256

print("[PASS] All 30 exported figure checksums")


print("\n===== GENERATING VISUAL REVIEW SHEET =====")

images = sorted(
    FIG.glob("*.png")
)

assert len(images) == 10

fig, axes = plt.subplots(
    5, 2,
    figsize=(15, 21)
)

for ax, path in zip(
    axes.flat,
    images
):

    with Image.open(path) as image:

        image.thumbnail(
            (1200, 900)
        )

        ax.imshow(
            np.asarray(image)
        )

    ax.set_title(
        path.stem.replace("_", " "),
        fontsize=10
    )

    ax.axis("off")

fig.suptitle(
    "Final Research Figures — Visual Review",
    fontsize=16
)

fig.tight_layout()

fig.savefig(
    DOC / "figure_review_sheet.pdf",
    bbox_inches="tight"
)

fig.savefig(
    DOC / "figure_review_sheet.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

print("[PASS] Visual review sheet created")


print("\n===== GENERATING FINAL RESEARCH DOCUMENTATION =====")

evidence = load_json(
    FIG / "research_evidence_summary.json"
)

original_comparison = heldout_metrics[
    heldout_metrics.model.isin([
        "gradient_boosting",
        "history_aware_recurrence"
    ])
][
    [
        "split",
        "model",
        "average_precision",
        "f1",
        "roc_auc",
        "brier_score"
    ]
].round(4)

fresh_comparison = fresh_metrics[
    fresh_metrics.scenario == "novel_pooled"
][
    [
        "model",
        "average_precision",
        "f1",
        "roc_auc",
        "brier_score"
    ]
].round(4)

recovery_comparison = pooled.reset_index()[
    [
        "policy",
        "unsafe_trusted_sensor_frames",
        "premature_restorations",
        "premature_restoration_rate",
        "controller_mode_switches",
        "normal_operation_rate",
        "cost"
    ]
].round(4)

bootstrap = pd.read_csv(
    FINAL / "prediction_bootstrap.csv"
).round(4)

report = f"""
# Autonomous Vehicle Sensor Failure Prediction and Recovery

## Project status

Experimental implementation, model training, controlled
evaluation, paired simulation trials, statistical analysis,
ablation studies and research evidence generation completed.

## Abstract

This project investigates history-aware sensor failure recurrence
prediction and risk-aware recovery supervision for autonomous
vehicles. Camera, LiDAR and radar telemetry is collected using
CARLA 0.9.10. Controlled synthetic fault schedules are applied
to the telemetry, and causal recurrence memory features are used
to estimate the probability of a future sensor failure onset.

A risk-aware supervisor controls sensor restoration based on
observed health, a minimum healthy dwell interval and predicted
recurrence risk. The framework is evaluated against conventional
prediction and recovery baselines.

Results indicate improvements in recurrence prediction on
in-distribution and unseen-map conditions. Under newly defined
fault processes, the original proposed supervisor reduces the
experimental weighted recovery cost by
{evidence["original_cost_reduction_percent"]:.2f}%
relative to the short-history predictive recovery supervisor.
However, conservative restoration reduces normal operating
availability, and prediction superiority is not observed
consistently across all unfamiliar fault processes.

## Research gap

Reactive recovery policies may restore sensors immediately
after apparent recovery without explicitly considering
historical recurrence patterns.

This project investigates whether causal recurrence memory
and risk-aware restoration improve recovery decisions under
controlled sensor fault conditions.

The gap is an experimentally investigated hypothesis,
not a claim that all previously published systems lack
predictive recovery mechanisms.

## Proposed architecture

1. Synchronized camera, LiDAR and radar telemetry.
2. Observable sensor health detection.
3. Short-history feature extraction.
4. Explicit causal recurrence memory.
5. Gradient boosting recurrence prediction.
6. Risk-aware sensor restoration supervisor.
7. Normal, degraded and fallback operating modes.

The original model uses 160 features.
The compact alternative uses 142 features.

## Experimental configuration

- Simulator: CARLA 0.9.10.
- Sensor frequency: 10 Hz.
- History window: 60 frames (6 seconds).
- Forecast horizon: 20 frames (2 seconds).
- Nominal minimum recovery dwell: 5 frames (0.5 seconds).
- Original parent driving episodes: 40.
- Fresh parent driving episodes: 10.
- Derived experimental episodes: 290.
- Derived sensor observations: 1,044,000.
- Original held-out prediction targets: 112,336 per model.
- Fresh independent prediction targets: 61,907 per model.
- Fresh replay recovery experiments: 240.
- Separate paired live CARLA trials: 10.

Derived sensor observations include multiple synthetic
fault variants of the same independently collected telemetry.

## Original held-out prediction results

{markdown_table(original_comparison)}

## Fresh novel-fault prediction results

{markdown_table(fresh_comparison)}

## Fresh recovery evaluation

{markdown_table(recovery_comparison)}

## Independent prediction confidence intervals

{markdown_table(bootstrap)}

## Principal recovery findings

Relative to the implemented short-history predictive supervisor
on the pooled novel fault processes, the original proposed
supervisor achieved:

- {evidence["original_cost_reduction_percent"]:.2f}% lower experimental recovery cost.
- {evidence["original_unsafe_frame_reduction_percent"]:.2f}% fewer unsafe trusted sensor frames.
- {evidence["original_premature_restoration_count_reduction_percent"]:.2f}% fewer premature restoration events.
- {evidence["original_mode_switch_reduction_percent"]:.2f}% fewer controller mode switches.

These are measured point estimates, not universal safety
guarantees or proof of statistical recovery superiority.

Normal operation decreased from
{100 * evidence["short_history_normal_operation_rate"]:.2f}%
to {100 * evidence["original_normal_operation_rate"]:.2f}%.

## Architectural ablation

Explicit recurrence memory provides the strongest demonstrated
architectural contribution under familiar conditions and unseen maps.

The compact model removes long-window temporal statistics.
It was selected using a validation-domain robustness criterion,
but its fresh novel-fault AP improvement versus the original
full model was inconclusive. The compact model also
underperformed the short-history predictor in novel-fault AP.

## Baseline attribution

The original Dynamic Simplex repository was inspected at commit:

{commit}

Repository:
https://github.com/BaitingLuo/Dynamic_Simplex

Related implementation reference:
https://arxiv.org/abs/2302.09750

The complete original system was not reproduced because its
required pretrained checkpoints were unavailable.

The short-history predictive supervisor is our implemented
comparison baseline inspired by predictive recovery concepts.
It is not an exact reproduction of Dynamic Simplex.

## Limitations

- Faults are synthetic telemetry-level perturbations.
- Weather settings are simulated, not real-world field data.
- Fault distributions are experimental assumptions.
- Derived observations share parent driving episodes.
- Independent episode counts remain limited.
- The recovery objective uses experimental cost weights.
- The original full Dynamic Simplex system was not reproduced.
- Prediction performance does not improve under every condition.
- Conservative restoration can reduce operational availability.
- The final independent recovery evaluation is offline replay.
- Separate live CARLA trials use simulator waypoint-based control,
  rather than a complete perception-driven production AV stack.
- No real-world safety certification is claimed.

## Conclusion

History-aware recurrence prediction provides useful information
for conservative sensor recovery decisions within the experimental
CARLA setting. The strongest demonstrated benefit is improved
recovery decision outcomes under the specified cost function,
rather than universally superior prediction accuracy.

Further research should use independently measured sensor
failure data, larger experimental samples, realistic perception
pipelines, and broader closed-loop validation.

## Research evidence

All figures, source result tables, experiment configurations,
trained model artifacts and reproducibility documentation
are supplied in the local research package.
"""

(DOC / "final_research_report.md").write_text(
    report.strip() + "\n"
)

reproduction = """
# Reproduction Guide

## Environment

- Windows CARLA 0.9.10 simulator.
- WSL Ubuntu 22.04.
- Python 3.7 CARLA client environment: carla37.
- Python 3.11 research environment: research311.
- Legacy baseline environment: simplex_baseline.

Use the recorded environment configuration and package lists.
The CARLA binaries and original third-party baseline repository
are not included in the research ZIP.

Restore dependencies and simulator files separately using their
legitimate distributions.

## Reproduce completed numerical evaluation

From the research project root:

    micromamba activate research311
    python Scripts/statistical_validation.py
    python Scripts/generate_publication_figures.py

## Reproduce final frozen independent evaluation

    micromamba activate research311
    python Scripts/final_independent_evaluation.py evaluate

This uses the existing collected final data and frozen models.
Do not modify the frozen source files, models or configuration.

## Live simulator demonstration

Start the native Windows CARLA server.

In WSL:

    cd ~/Autonomous_Recovery_Research
    source tools/activate_carla.sh
    python Scripts/run_closed_loop.py

Use a dedicated simulation instance without other active actors.

Review the live experiment script and configuration before
execution. Re-running experiments can create new output files.

## Original baseline

Acquire the original source repository separately and check
out the documented commit. Review its licensing requirements.
The unavailable original pretrained checkpoints remain a
reproduction limitation.

## Figures

Results/publication_figures contains PNG, PDF and SVG exports.
The visual review sheet is in Documentation/final_project.

Check figure labels, sizes and readability before submission.

## Integrity

The package manifest records SHA-256 hashes of archived files.
The frozen independent protocol records model and configuration
hashes. The figure manifest records all figure checksums.

Recomputed numerical metrics are verified against the saved
prediction records. This does not guarantee identical physical
simulation behavior on different hardware.
"""

(DOC / "reproduction_guide.md").write_text(
    reproduction.strip() + "\n"
)

(DOC / "README.md").write_text(
    """
# Final Research Project

Start with:

- final_research_report.md
- reproduction_guide.md
- figure_review_sheet.pdf
- final_verification.json
- verified_final_recovery_metrics.csv

The final research report is a project evidence summary,
not a fully formatted, peer-reviewed conference paper.

The original 160-feature model and the 142-feature compact
alternative are both preserved.

All experimental limitations must be retained when presenting
or submitting the research.
""".strip() + "\n"
)

environment = subprocess.check_output(
    [
        sys.executable,
        "-m", "pip", "freeze"
    ],
    text=True
)

(DOC / "research_environment_final.txt").write_text(
    environment
)


print("\n===== FINAL IMPLEMENTATION VERIFICATION =====")

verification = {
    "planned_implementation_steps": 36,

    "original_parent_episodes": 40,

    "fresh_parent_episodes": 10,

    "total_parent_episodes": 50,

    "derived_experimental_episodes": 290,

    "derived_sensor_observations": 1044000,

    "original_prediction_metric_rows_verified": count,

    "fresh_prediction_metric_rows_verified": fresh_count,

    "recovery_cost_records_verified": 240,

    "ablation_models_verified": 5,

    "publication_figure_files_verified": 30,

    "baseline_commit_verified": True,

    "baseline_working_tree_clean": baseline_clean,

    "fresh_raw_data_checksums_verified": True,

    "frozen_artifacts_verified": True,

    "full_original_baseline_reproduced": False,

    "real_world_safety_certified": False,

    "manual_figure_visual_review_required": True,

    "conference_paper_peer_reviewed": False,

    "all_implementation_checks_passed": True
}

(DOC / "final_verification.json").write_text(
    json.dumps(verification, indent=4)
)

print(json.dumps(verification, indent=4))


print("\n===== PREPARING FINAL LOCAL RESEARCH PACKAGE =====")

stamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

destination = (
    Path("/mnt/a/Autonomous_Recovery_Research")
    / "Final_Deliverables"
    / stamp
)

destination.mkdir(
    parents=True,
    exist_ok=False
)

included = set()


def include_directory(relative, suffixes):

    folder = ROOT / relative

    if not folder.is_dir():
        return

    for path in folder.rglob("*"):

        if (
            not path.is_file()
            or path.is_symlink()
            or "__pycache__" in path.parts
            or any(
                part.startswith(".")
                for part in path.relative_to(ROOT).parts
            )
            or path.suffix.lower() not in suffixes
        ):
            continue

        included.add(path)


include_directory(
    "Scripts",
    {".py"}
)

include_directory(
    "Tests",
    {".py"}
)

include_directory(
    "Configs",
    {".json", ".yaml", ".yml", ".csv", ".txt"}
)

for directory in [
    "Models/baseline_prediction",
    "Models/proposed",
    "Models/ablation",
    "Models/robust"
]:

    include_directory(
        directory,
        {".joblib", ".pt", ".json"}
    )

for directory in [
    "Datasets/raw/multi_episode",
    "Datasets/raw/final_independent",
    "Datasets/processed/research_dataset",
    "Datasets/processed/final_independent"
]:

    include_directory(
        directory,
        {".csv", ".json", ".npz", ".txt"}
    )

include_directory(
    "Results",
    {
        ".csv", ".json", ".jsonl",
        ".gz", ".png", ".pdf",
        ".svg", ".txt", ".npy"
    }
)

include_directory(
    "Documentation/final_project",
    {".md", ".csv", ".json", ".txt", ".png", ".pdf"}
)

include_directory(
    "Documentation/environment",
    {".txt", ".yml", ".yaml"}
)

include_directory(
    "Documentation/research",
    {".txt", ".md"}
)

include_directory(
    "Documentation/baselines",
    {".txt", ".md"}
)

activation = (
    ROOT / "tools/activate_carla.sh"
)

if activation.is_file():

    included.add(activation)

included = sorted(included)

manifest_rows = []

for path in included:

    manifest_rows.append({
        "path": str(path.relative_to(ROOT)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path)
    })

package_manifest = pd.DataFrame(
    manifest_rows
)

manifest_path = (
    destination / "package_manifest.csv"
)

package_manifest.to_csv(
    manifest_path,
    index=False
)

archive_path = (
    destination /
    "Autonomous_Recovery_Research_Final.zip"
)

with zipfile.ZipFile(
    archive_path,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6
) as archive:

    for path in included:

        archive.write(
            path,
            str(path.relative_to(ROOT))
        )

    archive.write(
        manifest_path,
        "package_manifest.csv"
    )

print("\n===== VERIFYING FINAL ZIP ARCHIVE =====")

with zipfile.ZipFile(
    archive_path, "r"
) as archive:

    assert archive.testzip() is None

    for row in manifest_rows:

        with archive.open(
            row["path"]
        ) as file:

            digest = hashlib.sha256()

            for block in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                digest.update(block)

        assert digest.hexdigest() == row["sha256"]

    assert len(
        archive.namelist()
    ) == len(included) + 1

package_result = {
    "archive": str(archive_path),

    "archive_size_bytes":
        archive_path.stat().st_size,

    "archive_sha256":
        sha256(archive_path),

    "archived_source_and_evidence_files":
        len(included),

    "zip_crc_verified": True,

    "archived_file_hashes_verified": True,

    "third_party_simulator_binaries_included":
        False,

    "original_vendor_repository_included":
        False,

    "all_checks_passed": True
}

(destination / "package_verification.json").write_text(
    json.dumps(package_result, indent=4)
)

print(json.dumps(package_result, indent=4))

print("\n===== FINAL DELIVERABLE LOCATION =====")

print(destination)

print(
    "\nFINAL PROJECT IMPLEMENTATION "
    "AND PACKAGE VERIFICATION PASSED"
)
