import json
import hashlib

from pathlib import Path

import pandas as pd

ROOT = Path.cwd()

OUT = ROOT / "Results/v5/final_limitation_assessment"

OUT.mkdir(parents=True, exist_ok=True)


def read_json(path):

    return json.loads(
        Path(path).read_text()
    )


def sha(path):

    return Path(path).is_file() and hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def verify_hashes(hashes):

    for name, expected in hashes.items():

        assert sha(ROOT / name) == expected, name


def save_json(path, value):

    Path(path).write_text(
        json.dumps(
            value,
            indent=4,
            allow_nan=False
        )
    )


print("=" * 65)
print("FINAL PREDICTION AND RECOVERY ASSESSMENT")
print("=" * 65)

print("\n===== PROTECTING PREVIOUS RESEARCH =====")

protected = read_json(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen = read_json(
    ROOT /
    "Results/v5/independent_prediction_protocol/frozen_artifacts.json"
)

statistical = (
    ROOT / "Results/v5/independent_prediction_statistics"
)

statistical_hashes = read_json(
    statistical / "source_hashes.json"
)

verify_hashes(protected)
verify_hashes(frozen)
verify_hashes(statistical_hashes)

print("[PASS] Protected research unchanged")
print("[PASS] Frozen predictor unchanged")
print("[PASS] Statistical evidence verified")

print("\n===== LOADING VERIFIED RESEARCH RESULTS =====")

prediction_path = statistical / "verification.json"

recovery_path = (
    ROOT /
    "Results/v5/mixed_motion_recovery/verification.json"
)

prediction = read_json(prediction_path)

recovery = read_json(recovery_path)

assert prediction[
    "completed_implementation_step"
] == "89E"

assert recovery[
    "completed_implementation_step"
] == "88F"

assert prediction[
    "all_statistical_checks_passed"
]

assert recovery[
    "all_implementation_checks_passed"
]

assert prediction[
    "independent_predictive_superiority_supported"
]

assert prediction["primary_ci_lower"] > 0

assert not recovery[
    "development_gate_passed"
]

assert recovery["feasible_candidates"] == 0

assert recovery["selected_policy"] == "frozen_v4"

print("[PASS] Independent predictive superiority supported")

print(
    "[INFO] Recovery availability remains unresolved"
)

live_evidence = []

for path in (
    ROOT / "Results/v5"
).rglob("verification.json"):

    report = read_json(path)

    if report.get(
        "completed_implementation_step"
    ) == 84:

        if report.get(
            "completed_live_trials"
        ) == 168:

            live_evidence.append(
                (path, report)
            )

assert len(live_evidence) > 0

live_path, live = live_evidence[0]

assert live["all_statistical_checks_passed"]

assert not live[
    "v4_live_superiority_supported"
]

assert live[
    "v4_live_inferiority_supported"
]

for _, other in live_evidence:

    assert other == live

print("[PASS] V4 live experimental evidence verified")

print("\n===== FAULT FAMILY ASSESSMENT =====")

domain_path = statistical / "domain_generalization.csv"

domains = pd.read_csv(domain_path)

families = domains[
    domains["domain"] == "fault_family"
].copy()

assert len(families) == 4

better_than_v4 = int(
    (families["v5_gain_vs_v4_pp"] > 0).sum()
)

better_than_short = int(
    (families["v5_gain_vs_short_pp"] > 0).sum()
)

assert better_than_v4 == 3
assert better_than_short == 4

print(
    families[[
        "group",
        "v4_ap",
        "v5_ap",
        "v5_gain_vs_v4_pp",
        "v5_gain_vs_short_pp"
    ]].round(6).to_string(index=False)
)

print("\n===== FINAL LIMITATION CLASSIFICATION =====")

limitations = [
    {
        "limitation": "Predictive performance",
        "status": "improvement_supported",
        "evidence": (
            "V5 versus V4 AP difference "
            "with positive paired 95% interval"
        )
    },
    {
        "limitation": "Independent predictive generalization",
        "status": "supported_within_tested_conditions",
        "evidence": (
            "30 parents and 270433 matched targets"
        )
    },
    {
        "limitation": "Mixed-motion sensitivity",
        "status": "positive_sensitivity_interval",
        "evidence": (
            "29 motion-qualified parents"
        )
    },
    {
        "limitation": "Fault-family generalization",
        "status": "partially_resolved",
        "evidence": (
            "V5 improved over V4 in 3 of 4 families; "
            "subgroup analysis descriptive"
        )
    },
    {
        "limitation": "V4 closed-loop evaluation",
        "status": "experiment_completed",
        "evidence": (
            "168 live trials; route-progress "
            "inferiority observed"
        )
    },
    {
        "limitation": "Recovery availability optimization",
        "status": "unresolved",
        "evidence": (
            "No V5 recovery candidate satisfied "
            "all development constraints"
        )
    },
    {
        "limitation": "V5 live recovery superiority",
        "status": "not_established",
        "evidence": (
            "No recovery candidate approved "
            "for independent live testing"
        )
    },
    {
        "limitation": "Original Dynamic Simplex reproduction",
        "status": "incomplete_pending_reproduction_audit",
        "evidence": (
            "Exact upstream reproduction "
            "not established"
        )
    },
    {
        "limitation": "Full-text literature review",
        "status": "pending",
        "evidence": (
            "Literature discovery completed earlier; "
            "full-text assessment required"
        )
    },
    {
        "limitation": "Real-world safety certification",
        "status": "not_established",
        "evidence": (
            "Simulation research only"
        )
    }
]

table = pd.DataFrame(limitations)

table.to_csv(
    OUT / "limitation_status.csv",
    index=False
)

print(table[[
    "limitation",
    "status"
]].to_string(index=False))

source_files = [
    prediction_path,
    recovery_path,
    live_path,
    domain_path,
    statistical / "paired_prediction_statistics.csv",
    statistical / "source_hashes.json"
]

source_hashes = {
    str(path.relative_to(ROOT)): sha(path)
    for path in source_files
}

report = {
    "completed_implementation_step": 90,
    "official_title": (
        "A Multi-Sensor Failure Prediction and "
        "Risk-Aware Recovery Framework for Autonomous Vehicles"
    ),
    "selected_predictor": "v5_combined",
    "retained_recovery_policy": "frozen_v4",
    "independent_prediction_parents": 30,
    "independent_prediction_targets": 270433,
    "v5_average_precision": prediction[
        "v5_average_precision"
    ],
    "v4_average_precision": prediction[
        "v4_average_precision"
    ],
    "v5_vs_v4_gain_pp": prediction[
        "improvement_percentage_points"
    ],
    "v5_vs_v4_ci_lower": prediction[
        "primary_ci_lower"
    ],
    "v5_vs_v4_ci_upper": prediction[
        "primary_ci_upper"
    ],
    "predictive_improvement_supported": True,
    "fault_families_improved_vs_v4": better_than_v4,
    "fault_families_improved_vs_short": better_than_short,
    "fault_families_evaluated": 4,
    "v4_live_trials_completed": 168,
    "v4_live_route_progress": live[
        "v4_route_progress"
    ],
    "baseline_live_route_progress": live[
        "baseline_route_progress"
    ],
    "v4_live_superiority_supported": False,
    "v5_recovery_feasible_candidates": 0,
    "recovery_availability_resolved": False,
    "v5_live_recovery_approved": False,
    "independent_test_used_for_optimization": False,
    "new_model_training_performed": False,
    "new_policy_selection_performed": False,
    "original_dynamic_simplex_reproduced": False,
    "full_text_literature_review_completed": False,
    "real_world_safety_certified": False,
    "original_artifacts_unchanged": True,
    "all_assessment_checks_passed": True
}

verify_hashes(protected)
verify_hashes(frozen)
verify_hashes(statistical_hashes)
verify_hashes(source_hashes)

save_json(
    OUT / "source_hashes.json",
    source_hashes
)

save_json(
    OUT / "verification.json",
    report
)

documentation = [
    "# Final V5 Limitation Assessment",
    "",
    "## Supported prediction improvement",
    "",
    f"V5 AP: {prediction['v5_average_precision']:.6f}",
    f"V4 AP: {prediction['v4_average_precision']:.6f}",
    "",
    (
        "Independent predictive improvement is supported "
        "by the paired 95% bootstrap interval."
    ),
    "",
    "## Recovery limitation",
    "",
    (
        "V5 did not satisfy every development recovery "
        "constraint. Its recovery configuration is not "
        "approved for independent live vehicle evaluation."
    ),
    "",
    (
        "Predictive improvement must not be presented "
        "as proof of recovery superiority."
    ),
    "",
    "## Limitation register",
    ""
]

for item in limitations:

    documentation.extend([
        "### " + item["limitation"],
        "",
        "Status: " + item["status"],
        "",
        item["evidence"],
        ""
    ])

(
    ROOT / "Documentation/v5/final_limitation_assessment.md"
).write_text(
    "\n".join(documentation)
)

print("\n===== FINAL RESEARCH VERIFICATION =====")

print(json.dumps(report, indent=4))

print("=" * 65)
print("STEP 90 COMPLETED SUCCESSFULLY")
print("=" * 65)
