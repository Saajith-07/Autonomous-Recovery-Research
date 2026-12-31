import json
import hashlib

from pathlib import Path

import pandas as pd

ROOT = Path.cwd()

OUT = (
    ROOT /
    "Results/v5_extension/refined_recovery_protocol"
)

OUT.mkdir(parents=True, exist_ok=True)


def load(path):

    return json.loads(
        Path(path).read_text()
    )


def save(path, payload):

    Path(path).write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False
        )
    )


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


print("===== VERIFYING STEP 110 DEVELOPMENT DECISION =====")

validation = (
    ROOT /
    "Results/v5_extension/adaptive_validation"
)

previous = load(
    validation / "verification.json"
)

assert previous["completed_implementation_step"] == 110

assert previous["all_implementation_checks_passed"]

assert previous["feasible_adaptive_candidates"] == 0

assert previous["selected_policy"] == "frozen_v4"

assert not previous["acceptance_constraints_relaxed"]

assert not previous["independent_test_observations_loaded"]

assert previous[
    "closest_candidate_failed_constraints"
] == 1

assert previous[
    "closest_candidate_rejection_reasons"
] == "fallback_improvement"

print("[PASS] Previous development decision verified")


print("===== VERIFYING PREVIOUS OPTIMIZATION EVIDENCE =====")

optimization = (
    ROOT /
    "Results/v5_extension/adaptive_optimization"
)

for name, expected in load(

    optimization / "source_hashes.json"

).items():

    assert sha(ROOT / name) == expected, name

for name, expected in load(

    validation / "source_hashes.json"

).items():

    assert sha(ROOT / name) == expected, name

print("[PASS] Previous optimization evidence unchanged")


print("===== QUANTIFYING REMAINING RECOVERY GAP =====")

comparison = pd.read_csv(

    validation /
    "validated_candidate_comparison.csv"

).set_index("policy")

anchor_name = previous[
    "closest_candidate_diagnostic_only"
]

anchor = comparison.loc[anchor_name]

baseline = comparison.loc["frozen_v4"]

frames = int(baseline["frames"])

baseline_fallback = int(
    baseline["fallback_frames"]
)

anchor_fallback = int(
    anchor["fallback_frames"]
)

achieved = (
    baseline_fallback - anchor_fallback
)

required = (
    frames + 99
) // 100

remaining = required - achieved

assert frames == 268800

assert baseline_fallback == 37043

assert achieved == 865

assert required == 2688

assert remaining == 1823

gap = {

    "reference_policy": "frozen_v4",

    "diagnostic_anchor": anchor_name,

    "baseline_fallback_frames":
        baseline_fallback,

    "anchor_fallback_frames":
        anchor_fallback,

    "achieved_fallback_frame_reduction":
        achieved,

    "required_fallback_frame_reduction":
        required,

    "additional_fallback_frame_reduction_needed":
        remaining,

    "anchor_failed_constraints": 1,

    "anchor_passed_constraints": 9,

    "anchor_is_deployment_approved": False
}

save(
    OUT / "remaining_recovery_gap.json",
    gap
)

print(json.dumps(gap, indent=2))


print("===== FREEZING REFINED RECOVERY DESIGN =====")

old_protocol_path = (
    ROOT /
    "Configs/v5_extension/adaptive_recovery_protocol.json"
)

old_protocol = load(old_protocol_path)

anchor_parameters = old_protocol[
    "candidates"
][anchor_name]

assert anchor_parameters["rescue_enabled"]

candidates = {}

# Bounded, predeclared parameter exploration.
# These are development candidates, not approved policies.

for threshold in (0.15, 0.18):

    for prolonged_fallback in (15, 30):

        for confirmation in (5, 10):

            name = (

                f"selective_r{threshold:.2f}"

                f"_f{prolonged_fallback}"

                f"_c{confirmation}"
            )

            candidates[name] = {

                "base_parameters":
                    dict(anchor_parameters),

                "selective_rescue_enabled": True,

                "selective_v5_risk_threshold":
                    threshold,

                "selective_v4_risk_ceiling":
                    0.30,

                "minimum_fallback_frames":
                    prolonged_fallback,

                "selective_low_risk_confirmations":
                    confirmation,

                "minimum_selective_healthy_dwell":
                    15,

                "require_exactly_two_quarantined_sensors":
                    True,

                "maximum_selective_restorations_per_frame":
                    1,

                "require_finite_dual_model_risks":
                    True,

                "preserve_recurrence_extra_dwell":
                    True
            }

assert len(candidates) == 8

protocol = {

    "implementation_step": 111,

    "extension_authorized": True,

    "previous_completed_step": 110,

    "original_protocol_preserved": True,

    "original_acceptance_constraints_preserved":
        True,

    "previous_candidate_results_preserved":
        True,

    "primary_baseline": "frozen_v4",

    "diagnostic_anchor": anchor_name,

    "diagnostic_anchor_parameters":
        anchor_parameters,

    "new_candidate_count": len(candidates),

    "candidates": candidates,

    "selective_recovery_principles": [

        "Maintain immediate observable fault quarantine",

        "Preserve standard recovery and original rescue logic",

        "Consider additional selective rescue only during prolonged fallback",

        "Require sustained finite dual-model risk evidence",

        "Limit additional restoration to a single sensor",

        "Permit selective restoration only when it can transition fallback to degraded mode",

        "Preserve additional dwell after recurrent observable failures",

        "Do not use actual future observations or injected fault labels in decisions"
    ],

    "existing_development_evaluation": {

        "parents": 16,

        "fault_episodes": 224,

        "purpose": "Candidate selection",

        "v4_risk_calibration":
            "Frozen deployment calibration",

        "v5_risk_calibration":
            "Parent-heldout calibration"
    },

    "fresh_development_confirmation": {

        "planned_parents": 10,

        "planned_maps": 5,

        "planned_parent_episodes_per_map": 2,

        "planned_control_frames": 12000,

        "planned_fault_families_per_parent": 10,

        "planned_derived_fault_episodes": 100,

        "candidate_selection_before_collection":
            True,

        "candidate_parameters_frozen_before_collection":
            True,

        "prediction_models_retrained": False,

        "use_frozen_deployment_calibrators": True,

        "new_scenario_seeds_required": True,

        "new_fault_schedule_seeds_required": True,

        "candidate_retuning_on_confirmation_data":
            False,

        "classification": "Development confirmation; not final independent test"
    },

    "acceptance_criteria": {

        "aggregate_unsafe_not_increased": True,

        "parent_unsafe_not_increased": True,

        "fault_domain_unsafe_not_increased": True,

        "healthy_withholding_not_increased": True,

        "premature_count_not_increased": True,

        "premature_rate_not_increased": True,

        "normal_rate_not_decreased": True,

        "minimum_fallback_reduction_pp": 1.0,

        "broad_domain_fallback_not_increased":
            True,

        "observable_faults_trusted": 0
    },

    "selection_rule": [

        "All development constraints must pass",

        "Maximize fallback reduction",

        "Minimize unsafe sensor exposure",

        "Minimize premature restorations",

        "Minimize healthy sensor withholding",

        "Candidate identifier as deterministic tie-break"
    ],

    "require_existing_development_gate": True,

    "require_fresh_development_confirmation_gate":
        True,

    "maximum_new_optimization_rounds_in_this_amendment":
        1,

    "retain_frozen_v4_if_no_candidate_passes":
        True,

    "retain_frozen_v4_if_fresh_confirmation_fails":
        True,

    "independent_test_based_policy_selection":
        False,

    "safety_constraints_relaxed": False,

    "independent_live_v5_experiment_approved":
        False,

    "real_world_safety_certified": False
}

protocol_path = (

    ROOT /

    "Configs/v5_extension/refined_recovery_protocol.json"
)

save(
    protocol_path,
    protocol
)

print("[PASS] Eight refined candidate configurations frozen")
print("[PASS] Original ten acceptance constraints preserved")
print("[PASS] Fresh development confirmation requirements frozen")


print("===== UPDATING MAIN IMPLEMENTATION ROADMAP =====")

steps = {

    111:
        "Refined recovery research protocol",

    112:
        "Selective adaptive recovery implementation",

    113:
        "Constrained development optimization",

    114:
        "Fresh development data collection",

    115:
        "Fresh development policy validation",

    116:
        "Independent live CARLA experimental protocol",

    117:
        "Independent live experiments",

    118:
        "Statistical superiority evaluation",

    119:
        "Extended full-text literature review",

    120:
        "Research novelty assessment",

    121:
        "Conference manuscript formatting and approval",

    122:
        "Enhanced dashboard and final verification",

    123:
        "Extended V5 final packaging"
}

roadmap = {

    "previous_roadmap_preserved": True,

    "previous_completed_steps": 110,

    "revised_final_step": 123,

    "additional_steps_added": 5,

    "main_steps_only": True,

    "remaining_implementation": [

        {

            "step": number,

            "description": description
        }

        for number, description in steps.items()
    ],

    "conditional_experiments": {

        "114":
            "Requires a candidate passing Step 113",

        "115":
            "Requires completed fresh development collection",

        "116_to_118":
            "Optimized V5 comparison requires both development gates and successful pilot"
    }
}

save(
    OUT / "revised_implementation_roadmap.json",
    roadmap
)


print("===== EXPORTING IMPLEMENTATION SOURCE AUDIT =====")

audit = Path(

    "/mnt/a/Autonomous_Recovery_Research/"

    "step111_refined_recovery_source_audit.txt"
)

files = [

    ROOT /
    "Scripts/v5_extension/adaptive_recovery_supervisor.py",

    ROOT /
    "Scripts/v5_extension/optimize_adaptive_recovery.py",

    ROOT /
    "Configs/v5_extension/adaptive_recovery_protocol.json",

    ROOT /
    "Configs/v5_extension/refined_recovery_protocol.json",

    ROOT /
    "Results/v5_extension/adaptive_validation/candidate_diagnostic_ranking.csv",

    ROOT /
    "Results/v5_extension/adaptive_validation/constraint_bottlenecks.csv"
]

for path in (

    ROOT / "Scripts/v5"

).glob("*.py"):

    name = path.name.lower()

    if "mixed_motion" not in name:
        continue

    if any(

        part in name

        for part in ("collect", "generate", "prepare")

    ):

        files.append(path)


with audit.open("w") as file:

    file.write(
        "STEP 111 REFINED RECOVERY SOURCE AUDIT\n\n"
    )

    for path in sorted(set(files)):

        assert path.is_file(), path

        file.write(

            "\n===== FILE: "

            + str(path.relative_to(ROOT))

            + " =====\n"
        )

        file.write(
            path.read_text(errors="replace")
        )

        file.write("\n")

print("[PASS] Refined recovery source audit exported")


print("===== FREEZING PROTOCOL INTEGRITY =====")

hashes = {

    str(path.relative_to(ROOT)):
        sha(path)

    for path in files
}

hashes[

    str(

        (
            OUT /
            "revised_implementation_roadmap.json"
        ).relative_to(ROOT)
    )

] = sha(
    OUT / "revised_implementation_roadmap.json"
)

save(
    OUT / "source_hashes.json",
    hashes
)

report = {

    "completed_implementation_step": 111,

    "previous_steps_completed": 110,

    "revised_final_step": 123,

    "additional_main_steps_added": 5,

    "previous_recovery_candidates_preserved": 26,

    "diagnostic_anchor": anchor_name,

    "anchor_passed_constraints": 9,

    "anchor_failed_constraints": 1,

    "additional_fallback_frames_needed": 1823,

    "new_refined_candidates_frozen": 8,

    "fresh_development_parents_planned": 10,

    "fresh_development_fault_episodes_planned": 100,

    "fresh_development_confirmation_required":
        True,

    "acceptance_constraints_relaxed": False,

    "original_protocol_preserved": True,

    "refined_supervisor_implemented": False,

    "new_policy_selected": False,

    "models_retrained": False,

    "new_simulations_executed": 0,

    "independent_test_observations_loaded": False,

    "recovery_availability_resolved": False,

    "live_v5_experiment_approved": False,

    "previous_artifacts_unchanged": True,

    "source_audit_exported": True,

    "all_implementation_checks_passed": True
}

save(
    OUT / "verification.json",
    report
)

print(json.dumps(report, indent=2))

print("=" * 65)
print("STEP 111 REFINED RECOVERY PROTOCOL COMPLETED")
print("=" * 65)

