import json
import hashlib
import argparse
import subprocess

from pathlib import Path
from datetime import datetime

ROOT = Path.cwd()

OUT = ROOT / "Results/v5_extension/protocol"

DOC = ROOT / "Documentation/v5_extension"

CONFIG = ROOT / "Configs/v5_extension"

WINDOWS = Path(
    "/mnt/a/Autonomous_Recovery_Research"
)

V5_ARCHIVE = (
    WINDOWS
    / "Final_Deliverables"
    / "20261227_170015_958224"
    / "Autonomous_Recovery_Research_V5_Final.zip"
)

EXPECTED_V5_SHA = (
    "20ef142903ad4874c947f4ea574229b76ce"
    "ad56f4554edc512862521a74f32af"
)

OUT.mkdir(parents=True, exist_ok=True)

DOC.mkdir(parents=True, exist_ok=True)

CONFIG.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--verify-only",
    action="store_true"
)

args = parser.parse_args()


def sha(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def frozen_json(path, data):

    if path.exists():

        assert read_json(path) == data, (
            "Previously frozen artifact differs: "
            + str(path)
        )

    else:

        path.write_text(
            json.dumps(data, indent=4),
            encoding="utf-8"
        )


def verify_hash_map(path):

    records = read_json(path)

    assert isinstance(records, dict)
    assert records

    for relative, expected in records.items():

        source = ROOT / relative

        assert source.is_file(), source

        assert sha(source) == expected, (
            "Protected artifact changed: " + relative
        )

    return len(records)


print("=" * 65)
print("EXTENDED V5 RESEARCH PROTOCOL")
print("=" * 65)


print("\n===== VERIFYING COMPLETED V5 ARCHIVE =====")

assert V5_ARCHIVE.is_file(), V5_ARCHIVE

assert sha(V5_ARCHIVE) == EXPECTED_V5_SHA, (
    "Completed V5 archive checksum mismatch"
)

print("[PASS] Final V5 archive preserved")


print("\n===== VERIFYING PREVIOUS IMPLEMENTATION STATUS =====")

package = read_json(
    ROOT / "Results/v5/final_package"
    / "verification.json"
)

integrity = read_json(
    ROOT / "Results/v5/final_integrity"
    / "verification.json"
)

assert package["completed_implementation_step"] == 102

assert package["planned_implementation_completed"]

assert package["all_archive_verification_checks_passed"]

assert package["archive_sha256"] == EXPECTED_V5_SHA

assert integrity["all_implementation_checks_passed"]

assert integrity["protected_research_unchanged"]

print("[PASS] All 102 previous milestones completed")


print("\n===== VERIFYING HISTORICAL PROTECTION MANIFESTS =====")

manifests = {
    "previous_research": (
        ROOT / "Results/v4/protocol"
        / "protected_artifacts.json"
    ),
    "frozen_v4": (
        ROOT / "Results/v4/independent_protocol"
        / "frozen_artifacts.json"
    ),
    "frozen_v5": (
        ROOT / "Results/v5/independent_prediction_protocol"
        / "frozen_artifacts.json"
    )
}

counts = {}

for name, path in manifests.items():

    assert path.is_file(), path

    counts[name] = verify_hash_map(path)

    print(
        "[PASS]",
        name,
        ":",
        counts[name],
        "artifacts"
    )

assert counts["previous_research"] == 2051

assert counts["frozen_v4"] == 54

assert counts["frozen_v5"] == 138


print("\n===== VERIFYING FROZEN V5 DELIVERABLE FILES =====")

previous_v5_manifest = read_json(
    ROOT / "Results/v5/final_integrity"
    / "v5_artifact_manifest.json"
)

assert len(previous_v5_manifest) == 1765

for index, (relative, item) in enumerate(
    previous_v5_manifest.items(), 1
):

    path = ROOT / relative

    assert path.is_file(), path

    assert path.stat().st_size == item["size_bytes"]

    assert sha(path) == item["sha256"], relative

    if index % 250 == 0:

        print(
            "Verified:",
            index,
            "/",
            len(previous_v5_manifest),
            flush=True
        )

print("[PASS] All 1765 frozen V5 files unchanged")


print("\n===== VERIFYING ORIGINAL BASELINE REPOSITORY =====")

baseline = ROOT / "Baselines/Dynamic_Simplex"

assert baseline.is_dir(), baseline

commit = subprocess.check_output(
    [
        "git",
        "--no-optional-locks",
        "-C",
        str(baseline),
        "rev-parse",
        "HEAD"
    ],
    text=True
).strip()

assert commit == (
    "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
)

tracked_changes = subprocess.check_output(
    [
        "git",
        "--no-optional-locks",
        "-C",
        str(baseline),
        "status",
        "--porcelain",
        "--untracked-files=no"
    ],
    text=True
).strip()

assert not tracked_changes

print("[PASS] Original repository unchanged")


print("\n===== PROTECTING ALL EXISTING RESEARCH FILES =====")

snapshot = OUT / "protected_artifacts.json"

if snapshot.exists():

    protected_count = verify_hash_map(snapshot)

    print(
        "[PASS] Existing protection snapshot verified:",
        protected_count
    )

else:

    assert not args.verify_only, (
        "Protection snapshot has not been created"
    )

    protected = {}

    for folder in [
        "Scripts",
        "Configs",
        "Models",
        "Datasets",
        "Results",
        "Dashboard",
        "Documentation",
        "Tests",
        "tools"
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

            relative = path.relative_to(ROOT)

            if "v5_extension" in relative.parts:
                continue

            if "__pycache__" in relative.parts:
                continue

            if any(
                part.startswith(".")
                for part in relative.parts
            ):

                continue

            if path.suffix in {
                ".pyc",
                ".tmp",
                ".part",
                ".partial",
                ".lock"
            }:

                continue

            protected[relative.as_posix()] = sha(path)

            count += 1

        print("[PASS]", folder, ":", count, "files")

    assert len(protected) >= 1765

    frozen_json(snapshot, protected)

    protected_count = len(protected)

    print(
        "[PASS] New protection snapshot created:",
        protected_count
    )


print("\n===== FREEZING EXTENDED RESEARCH OBJECTIVES =====")

protocol = {
    "project_title": (
        "A Multi-Sensor Failure Prediction and "
        "Risk-Aware Recovery Framework for Autonomous Vehicles"
    ),
    "extension_name": "V5 Advanced Research Extension",
    "implementation_start_step": 103,
    "planned_final_step": 118,
    "planned_additional_steps": 16,
    "selected_reproduction_option": 3,
    "external_author_dependency_required": False,
    "original_checkpoint_reconstruction_claimed": False,
    "original_repository_modified": False,
    "parent_archive_sha256": EXPECTED_V5_SHA,
    "objectives": [
        "Develop independently implemented Dynamic Simplex-inspired reference policy",
        "Improve recovery availability under predefined safety constraints",
        "Evaluate optimized V5 recovery in fresh independent live CARLA scenarios",
        "Complete broader literature and research novelty assessment",
        "Prepare conference-specific manuscript and obtain human author approval"
    ],
    "reference_implementation": {
        "label": "Dynamic Simplex reference reimplementation",
        "exact_original_reproduction_claimed": False,
        "original_performance_controller_checkpoint": "unavailable",
        "original_vae_checkpoint": "unavailable",
        "required_design_elements": [
            "Performance and conservative control modes",
            "Forward safety switching",
            "Non-myopic reverse switching",
            "Stochastic future fault modelling",
            "Safety-performance reward tradeoff",
            "Explicit switching costs",
            "Documented differences from original architecture"
        ],
        "implementation_fidelity_audit_required": True,
        "component_validation_required": True,
        "direct_original_superiority_claim_allowed": False
    },
    "data_governance": {
        "optimization_scope": "development data only",
        "existing_training_data_allowed": True,
        "existing_validation_data_allowed": (
            "Only previously designated development data"
        ),
        "previous_independent_test_observations_for_training": False,
        "previous_independent_test_observations_for_calibration": False,
        "previous_independent_test_observations_for_policy_selection": False,
        "previous_aggregate_results_for_problem_motivation": True,
        "new_independent_scenario_seeds_required": True,
        "new_independent_fault_schedules_required": True,
        "final_test_model_adjustments_allowed": False,
        "final_test_policy_adjustments_allowed": False,
        "freeze_selected_policy_before_final_testing": True
    },
    "development_acceptance": {
        "reference_policy": "frozen_v4",
        "predictor": "frozen_v5_combined",
        "primary_availability_metric": "fallback_rate",
        "minimum_absolute_fallback_reduction_pp": 1.0,
        "normal_rate_must_not_decrease": True,
        "healthy_sensor_withholding_must_not_increase": True,
        "aggregate_unsafe_sensor_frames_must_not_increase": True,
        "per_parent_unsafe_sensor_frames_must_not_increase": True,
        "per_fault_domain_unsafe_sensor_frames_must_not_increase": True,
        "premature_restoration_rate_must_not_increase": True,
        "premature_restoration_counts_must_not_increase": True,
        "observable_active_faults_must_remain_quarantined": True,
        "oracle_fault_labels_used_only_for_offline_evaluation": True,
        "all_constraints_must_pass": True,
        "if_no_feasible_candidate": "Retain frozen recovery policy and report negative result"
    },
    "independent_live_evaluation": {
        "primary_comparator": "short_history_predictive",
        "secondary_comparators": [
            "frozen_v4",
            "validated_dynamic_simplex_reference"
        ],
        "primary_outcome": "route_progress",
        "primary_superiority_rule": (
            "Lower bound of paired 95 percent confidence "
            "interval for optimized V5 minus short-history "
            "route progress must exceed zero"
        ),
        "observed_safety_acceptance": {
            "collision_incident_count": 0,
            "observably_faulty_sensors_trusted": 0,
            "report_exposure_and_route_progress": True,
            "absence_of_collisions_is_not_safety_certification": True
        },
        "matched_scenarios_required": True,
        "matched_fault_schedules_required": True,
        "balanced_policy_order_required": True,
        "geometry_dependence_audit_required": True,
        "pilot_excluded_from_final_inference": True,
        "independent_experimental_unit": "scenario or unique geometry cluster",
        "sample_size_planning_required": True,
        "minimum_bootstrap_replicates": 5000,
        "multiplicity_plan_required": True,
        "detailed_protocol_frozen_before_final_trials": True,
        "superiority_not_guaranteed": True
    },
    "literature_assessment": {
        "existing_priority_papers": 20,
        "existing_full_text_reviews": 5,
        "remaining_priority_papers": 15,
        "remaining_full_text_acquisition_required": True,
        "citation_chaining_required": True,
        "updated_literature_search_required": True,
        "systematic_claim_comparison_required": True,
        "absolute_worldwide_novelty_guaranteed": False
    },
    "publication_requirements": {
        "target_conference_selection_required": True,
        "official_conference_template_required": True,
        "author_confirmation_required": True,
        "supervisor_approval_required": True,
        "peer_review_acceptance_guaranteed": False,
        "disclose_reproduction_limitations": True,
        "report_negative_experimental_results": True
    },
    "deployment": {
        "real_world_deployment_approved": False,
        "real_world_safety_certified": False,
        "simulation_and_research_only": True
    }
}

protocol_path = CONFIG / "extended_research_protocol.json"

if args.verify_only:

    assert protocol_path.exists()

frozen_json(protocol_path, protocol)

print("[PASS] Research objectives frozen")
print("[PASS] Development constraints frozen")
print("[PASS] Independent evaluation principles frozen")


print("\n===== PREPARING MAIN IMPLEMENTATION ROADMAP =====")

roadmap = {
    "103": "Extended research protocol and project protection",
    "104": "Original Dynamic Simplex architecture analysis",
    "105": "Independent reference implementation",
    "106": "Reference implementation testing and validation",
    "107": "Recovery availability root-cause analysis",
    "108": "Adaptive recovery supervisor development",
    "109": "Safety-constrained recovery optimization",
    "110": "Recovery policy validation and selection",
    "111": "Fresh independent CARLA experimental protocol",
    "112": "Independent live comparative vehicle experiments",
    "113": "Statistical superiority and safety-availability assessment",
    "114": "Extended full-text literature review",
    "115": "Comprehensive research novelty assessment",
    "116": "Conference manuscript formatting revision and approval",
    "117": "Enhanced dashboard and final integrity testing",
    "118": "Final extended V5 project packaging"
}

assert len(roadmap) == 16

frozen_json(
    OUT / "implementation_roadmap.json",
    roadmap
)


print("\n===== RECORDING FROZEN PROTOCOL INTEGRITY =====")

protocol_hashes = {
    str(protocol_path.relative_to(ROOT)): sha(protocol_path),
    str(snapshot.relative_to(ROOT)): sha(snapshot),
    str(
        (OUT / "implementation_roadmap.json")
        .relative_to(ROOT)
    ): sha(OUT / "implementation_roadmap.json")
}

frozen_json(
    OUT / "protocol_hashes.json",
    protocol_hashes
)


print("\n===== FINAL INTEGRITY VERIFICATION =====")

assert sha(V5_ARCHIVE) == EXPECTED_V5_SHA

assert verify_hash_map(snapshot) == protected_count

assert verify_hash_map(
    OUT / "protocol_hashes.json"
) == len(protocol_hashes)


verification = {
    "completed_implementation_step": 103,
    "previous_implementation_steps_completed": 102,
    "selected_option": 3,
    "extended_project_isolated": True,
    "original_v5_archive_preserved": True,
    "original_dynamic_simplex_repository_preserved": True,
    "historical_artifacts_verified": counts["previous_research"],
    "frozen_v4_artifacts_verified": counts["frozen_v4"],
    "frozen_v5_artifacts_verified": counts["frozen_v5"],
    "previous_v5_deliverable_artifacts_verified": len(
        previous_v5_manifest
    ),
    "total_existing_artifacts_protected": protected_count,
    "research_objectives_frozen": True,
    "development_acceptance_criteria_frozen": True,
    "independent_evaluation_principles_frozen": True,
    "detailed_final_experimental_protocol_pending": True,
    "planned_additional_main_steps": 16,
    "reference_implementation_completed": False,
    "recovery_availability_resolved": False,
    "v5_live_recovery_superiority_established": False,
    "global_novelty_verified": False,
    "conference_manuscript_approved": False,
    "independent_test_observations_used_for_optimization": False,
    "existing_models_modified": False,
    "new_models_trained": False,
    "new_simulations_executed": 0,
    "all_implementation_checks_passed": True
}

frozen_json(
    OUT / "verification.json",
    verification
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 103 EXTENDED RESEARCH PROTOCOL COMPLETED")
print("=" * 65)
