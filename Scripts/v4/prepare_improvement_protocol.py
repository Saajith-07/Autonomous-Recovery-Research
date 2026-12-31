import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

OUT = ROOT / "Results/v4/protocol"

ARCHIVE = Path(
    "/mnt/a/Autonomous_Recovery_Research/"
    "Final_Deliverables/"
    "20261225_013909_079250/"
    "Autonomous_Recovery_Research_V3_Final.zip"
)

EXPECTED_ARCHIVE_SHA = (
    "276a4b4decb3343089a45ea823db158248f69800f81f5b96c191529963614fbc"
)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


assert ARCHIVE.is_file()

assert sha256(
    ARCHIVE
) == EXPECTED_ARCHIVE_SHA

print("[PASS] Final Step 65 archive preserved")

print("===== PROTECTING V1, V2 AND V3 ARTIFACTS =====")

protected = {}

for folder in [
    "Scripts",
    "Configs",
    "Models",
    "Datasets",
    "Results",
    "Dashboard",
    "Documentation",
    "Tests"
]:

    base = ROOT / folder

    if not base.is_dir():
        continue

    count = 0

    for path in sorted(base.rglob("*")):

        if not path.is_file():
            continue

        if path.is_symlink():
            continue

        parts = path.relative_to(ROOT).parts

        if "v4" in parts:
            continue

        if "__pycache__" in parts:
            continue

        if any(
            part.startswith(".")
            for part in parts
        ):
            continue

        if path.suffix in [
            ".pyc", ".tmp", ".partial"
        ]:
            continue

        protected[
            path.relative_to(ROOT).as_posix()
        ] = sha256(path)

        count += 1

    print(
        f"[PASS] {folder}: {count} protected files"
    )

snapshot = OUT / "protected_artifacts.json"

if snapshot.exists():

    previous = json.loads(
        snapshot.read_text()
    )

    assert previous == protected, (
        "Previously protected artifact changed"
    )

else:

    snapshot.write_text(
        json.dumps(protected, indent=2)
    )

print("===== DEVELOPMENT DATA AUDIT =====")

manifest_path = (
    ROOT /
    "Datasets/processed/research_dataset/"
    "dataset_manifest.csv"
)

manifest = pd.read_csv(manifest_path)

development = manifest[
    manifest["split"].isin([
        "train", "validation"
    ])
].copy()

assert len(development) > 0

print(
    development.groupby(
        ["split", "scenario"]
    ).size().to_string()
)

audit = {
    "manifest_columns": list(development.columns),
    "development_episodes": (
        development["split"]
        .value_counts()
        .to_dict()
    ),
    "fault_scenarios": sorted(
        development["scenario"].unique().tolist()
    ),
    "observation_file_schema": []
}

for split in ["train", "validation"]:

    subset = development[
        development["split"] == split
    ]

    row = subset.iloc[0]

    observation_path = (
        ROOT / row["observation_path"]
    )

    with np.load(
        observation_path,
        allow_pickle=False
    ) as data:

        arrays = {
            key: {
                "shape": list(data[key].shape),
                "dtype": str(data[key].dtype)
            }
            for key in data.files
        }

    audit["observation_file_schema"].append({
        "split": split,
        "episode": row["episode_id"],
        "arrays": arrays
    })

(OUT / "development_data_audit.json").write_text(
    json.dumps(audit, indent=4)
)

print("[PASS] Development observations audited")
print("[PASS] Previous test observations not loaded")

print("===== FREEZING IMPROVEMENT CRITERIA =====")

protocol = {
    "phase": 4,
    "completed_previous_step": 65,
    "primary_priority": (
        "Predictive performance and generalization"
    ),
    "secondary_priority": (
        "Existing research comparison"
    ),
    "protected_final_archive_sha256": (
        EXPECTED_ARCHIVE_SHA
    ),
    "previous_independent_tests": (
        "Historical benchmark evidence only"
    ),
    "development": {
        "grouping": "Independent parent driving episode",
        "selection_split": "Grouped development validation",
        "normalization": "Training data only",
        "fault_family_holdout": True,
        "future_observations_allowed": False,
        "primary_metric": "Average precision",
        "secondary_metrics": [
            "ROC-AUC",
            "Brier score",
            "Log loss",
            "Calibration error",
            "F1",
            "Inference latency"
        ]
    },
    "model_selection": {
        "compare_against": [
            "Short-history gradient boosting",
            "Proposed V1",
            "Proposed V3",
            "GRU",
            "TCN",
            "Transformer",
            "Survival baseline"
        ],
        "select_using_previous_test_scores": False,
        "retain_negative_results": True,
        "report_fault_family_performance": True
    },
    "final_evaluation": {
        "fresh_independent_parent_episodes_required": True,
        "frozen_models_before_evaluation": True,
        "matched_prediction_targets": True,
        "bootstrap_unit": "Independent parent episode",
        "bootstrap_replicates": 5000,
        "compare_with_positive_prevalence": True,
        "report_paired_confidence_intervals": True
    },
    "research_claims": {
        "improvement_guaranteed": False,
        "exact_dynamic_simplex_reproduction_required_for_direct_claim": True,
        "real_world_safety_certified": False
    }
}

config = ROOT / "Configs/v4/improvement_protocol.json"

if config.exists():

    assert json.loads(
        config.read_text()
    ) == protocol

else:

    config.write_text(
        json.dumps(protocol, indent=4)
    )

print("[PASS] Improvement protocol frozen")

print("===== PREPARING SOURCE AUDIT =====")

sources = [
    ROOT / "Scripts/recurrence_memory.py",
    ROOT / "Scripts/prepare_research_dataset.py",
    ROOT / "Scripts/train_robust_recurrence.py",
    ROOT / "Scripts/v3/sequence_common.py",
    ROOT / "Scripts/v3/train_survival_baseline.py",
    ROOT / "Scripts/v3/risk_calibration.py"
]

for path in (
    ROOT / "Scripts/v2"
).glob("*.py"):

    if any(
        term in path.name.lower()
        for term in [
            "augment", "robust", "train", "fault"
        ]
    ):

        sources.append(path)

audit_path = Path(
    "/mnt/a/Autonomous_Recovery_Research/"
    "step66_prediction_improvement_audit.txt"
)

with audit_path.open("w", encoding="utf-8") as file:

    file.write(
        json.dumps(audit, indent=4)
        + "\n\n"
    )

    for path in sorted(set(sources)):

        if not path.is_file():
            continue

        file.write(
            "\n===== "
            + str(path.relative_to(ROOT))
            + " =====\n"
        )

        file.write(
            path.read_text()
        )

        file.write("\n")

report = {
    "completed_implementation_step": 66,
    "protected_artifacts": len(protected),
    "final_v3_archive_preserved": True,
    "previous_test_observations_loaded": False,
    "new_model_trained": False,
    "development_protocol_frozen": True,
    "root_cause_analysis_pending": True,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("===== FINAL PROTECTED ARTIFACT CHECK =====")

for name, digest in protected.items():

    assert sha256(
        ROOT / name
    ) == digest, name

assert sha256(
    ARCHIVE
) == EXPECTED_ARCHIVE_SHA

print("[PASS] All previous artifacts unchanged")

print("===== GENERATED SOURCE AUDIT =====")

print(audit_path)

print("STEP 66 COMPLETED SUCCESSFULLY")
