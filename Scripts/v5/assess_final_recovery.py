import csv
import json
import hashlib

from pathlib import Path

ROOT = Path.cwd()

OUT = ROOT / "Results/v5/final_recovery_assessment"

OUT.mkdir(parents=True, exist_ok=True)


def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


def write_csv(path, rows):

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def find_verification(step, required_keys):

    matches = []

    for path in (
        ROOT / "Results/v5"
    ).rglob("verification.json"):

        try:
            data = read_json(path)
        except (OSError, ValueError):
            continue

        if not isinstance(data, dict):
            continue

        if str(
            data.get("completed_implementation_step")
        ) != str(step):

            continue

        if all(key in data for key in required_keys):

            matches.append((path, data))

    assert len(matches) == 1, (
        "Expected one matching verification for step "
        + str(step)
        + "; found "
        + str([str(path) for path, _ in matches])
    )

    return matches[0]


print("=" * 65)
print("FINAL RECOVERY LIMITATION ASSESSMENT")
print("=" * 65)

print("\n===== LOCATING VERIFIED EXPERIMENTAL EVIDENCE =====")

live_path, live = find_verification(
    84,
    ["v4_route_progress", "baseline_route_progress"]
)

development_path, development = find_verification(
    "88F",
    [
        "feasible_candidates",
        "development_gate_passed",
        "v4_fallback_rate"
    ]
)

assessment_path, assessment = find_verification(
    90,
    [
        "predictive_improvement_supported",
        "recovery_availability_resolved"
    ]
)

novelty_path, novelty = find_verification(
    97,
    ["novelty_assessment_provisional"]
)

sources = [
    live_path,
    development_path,
    assessment_path,
    novelty_path
]

protected = {
    path: sha(path)
    for path in sources
}

for path in sources:

    print("[PASS]", path.relative_to(ROOT))


print("\n===== VALIDATING LIVE RECOVERY RESULTS =====")

assert live["completed_live_trials"] == 168

assert live["matched_scenarios"] == 56

assert live["control_steps"] == 100800

assert live["v4_live_superiority_supported"] is False

assert live["v4_live_inferiority_supported"] is True

assert live["primary_ci_upper"] < 0

assert live["all_statistical_checks_passed"]

baseline_progress = live["baseline_route_progress"]

v4_progress = live["v4_route_progress"]

difference_pp = (
    v4_progress - baseline_progress
) * 100

print(
    "Short-history route progress:",
    round(baseline_progress * 100, 4), "%"
)

print(
    "V4 route progress:",
    round(v4_progress * 100, 4), "%"
)

print(
    "V4 difference:",
    round(difference_pp, 4), "pp"
)

print(
    "95% paired confidence interval:",
    round(live["primary_ci_lower"] * 100, 4),
    "to",
    round(live["primary_ci_upper"] * 100, 4),
    "pp"
)


print("\n===== VALIDATING V5 RECOVERY DEVELOPMENT =====")

assert development["development_parent_episodes"] == 16

assert development["development_fault_episodes"] == 224

assert development["matched_offline_replays"] == 2240

assert development["new_recovery_configurations"] == 9

assert development["feasible_candidates"] == 0

assert development["development_gate_passed"] is False

assert development["selected_policy"] == "frozen_v4"

assert development["deployment_approved"] is False

assert development["independent_test_loaded"] is False

assert development["all_implementation_checks_passed"]

print(
    "Offline recovery replays:",
    development["matched_offline_replays"]
)

print(
    "New recovery configurations:",
    development["new_recovery_configurations"]
)

print(
    "Configurations passing every constraint:",
    development["feasible_candidates"]
)

print(
    "Retained recovery policy:",
    development["selected_policy"]
)


print("\n===== SEPARATING PREDICTION FROM RECOVERY =====")

assert assessment["predictive_improvement_supported"]

assert assessment["recovery_availability_resolved"] is False

assert assessment["v5_live_recovery_approved"] is False

assert assessment["original_dynamic_simplex_reproduced"] is False

assert novelty["global_novelty_verified"] is False

assert assessment["independent_test_used_for_optimization"] is False

assert assessment["original_artifacts_unchanged"]

print("[PASS] Predictive improvement supported")

print("[PASS] Recovery limitation retained")

print("[PASS] No unsupported vehicle superiority claim")


print("\n===== GENERATING RECOVERY EVIDENCE SUMMARY =====")

metrics = [
    {
        "metric": "Live closed-loop trials",
        "value": live["completed_live_trials"],
        "unit": "trials",
        "scope": "V4 independent vehicle evaluation"
    },
    {
        "metric": "Matched live scenarios",
        "value": live["matched_scenarios"],
        "unit": "scenarios",
        "scope": "V4 independent vehicle evaluation"
    },
    {
        "metric": "Short-history route progress",
        "value": baseline_progress * 100,
        "unit": "percent",
        "scope": "Live matched evaluation"
    },
    {
        "metric": "V4 route progress",
        "value": v4_progress * 100,
        "unit": "percent",
        "scope": "Live matched evaluation"
    },
    {
        "metric": "V4 route progress difference",
        "value": difference_pp,
        "unit": "percentage points",
        "scope": "V4 minus short-history baseline"
    },
    {
        "metric": "Route progress CI lower",
        "value": live["primary_ci_lower"] * 100,
        "unit": "percentage points",
        "scope": "Paired 95 percent bootstrap interval"
    },
    {
        "metric": "Route progress CI upper",
        "value": live["primary_ci_upper"] * 100,
        "unit": "percentage points",
        "scope": "Paired 95 percent bootstrap interval"
    },
    {
        "metric": "V5 predictive improvement over V4",
        "value": assessment["v5_vs_v4_gain_pp"],
        "unit": "percentage points",
        "scope": "Independent prediction evaluation"
    },
    {
        "metric": "Offline recovery replays",
        "value": development["matched_offline_replays"],
        "unit": "replays",
        "scope": "V5 development only"
    },
    {
        "metric": "New recovery configurations",
        "value": development["new_recovery_configurations"],
        "unit": "configurations",
        "scope": "V5 development only"
    },
    {
        "metric": "Feasible recovery configurations",
        "value": development["feasible_candidates"],
        "unit": "configurations",
        "scope": "All predefined constraints"
    }
]

write_csv(
    OUT / "recovery_evidence_summary.csv",
    metrics
)


print("\n===== DOCUMENTING REMAINING LIMITATIONS =====")

limitations = [
    {
        "limitation": "Failure recurrence prediction",
        "status": "improved",
        "evidence": "Independent positive paired confidence interval",
        "remaining_work": "External validation on real sensor telemetry"
    },
    {
        "limitation": "Excessive fallback operation",
        "status": "unresolved",
        "evidence": "Reduced live route progress under frozen V4",
        "remaining_work": "Develop availability-aware restoration under safety constraints"
    },
    {
        "limitation": "Recovery policy optimization",
        "status": "unresolved",
        "evidence": "Zero feasible new V5 recovery configurations",
        "remaining_work": "New development-only optimization and fresh independent evaluation"
    },
    {
        "limitation": "V5 live vehicle superiority",
        "status": "not_established",
        "evidence": "V5 predictor improvement does not validate recovery policy",
        "remaining_work": "Independent closed-loop V5 vehicle experiments after approval"
    },
    {
        "limitation": "Original Dynamic Simplex comparison",
        "status": "reproduction_blocked",
        "evidence": "Required original model checkpoints unavailable",
        "remaining_work": "Obtain original dependencies and reproduce source experiments"
    },
    {
        "limitation": "Real-world safety",
        "status": "not_established",
        "evidence": "Simulation and offline replay evaluation",
        "remaining_work": "Hardware-in-loop and controlled real-vehicle validation"
    }
]

write_csv(
    OUT / "remaining_recovery_limitations.csv",
    limitations
)


future_protocol = {
    "status": "future_research_not_executed",
    "retained_recovery_policy": "frozen_v4",
    "proposed_research_directions": [
        "Mode-dependent restoration risk thresholds",
        "Sensor-specific uncertainty-aware calibration",
        "Adaptive quarantine and restoration dwell times",
        "Explicit availability objectives under safety constraints"
    ],
    "mandatory_constraints": [
        "Use development data only for model selection",
        "Protect existing independent test evidence",
        "Preserve observable fault quarantine",
        "Require all predefined acceptance constraints to pass",
        "Perform fresh independent closed-loop evaluation"
    ],
    "deployment_approved": False,
    "real_world_safety_certified": False
}

write_json(
    OUT / "future_recovery_research_protocol.json",
    future_protocol
)


print("\n===== GENERATING FINAL LIMITATION REPORT =====")

report = [
    "# Final Recovery Limitation Assessment",
    "",
    "## Project",
    "",
    "A Multi-Sensor Failure Prediction and Risk-Aware Recovery Framework for Autonomous Vehicles",
    "",
    "## Independent Live Recovery Evaluation",
    "",
    "- Completed trials: " + str(live["completed_live_trials"]),
    "- Matched scenarios: " + str(live["matched_scenarios"]),
    "- Short-history route progress: {:.4f}%".format(
        baseline_progress * 100
    ),
    "- V4 route progress: {:.4f}%".format(
        v4_progress * 100
    ),
    "- Paired difference: {:.4f} percentage points".format(
        difference_pp
    ),
    "",
    "The V4 live recovery results support inferiority in route progress",
    "relative to the short-history baseline under the evaluated protocol.",
    "",
    "## V5 Recovery Development",
    "",
    "- Matched offline replays: " + str(
        development["matched_offline_replays"]
    ),
    "- New configurations: " + str(
        development["new_recovery_configurations"]
    ),
    "- Feasible configurations: " + str(
        development["feasible_candidates"]
    ),
    "- Retained recovery policy: frozen_v4",
    "",
    "The V5 predictor improves recurrence prediction, but this does",
    "not establish improved vehicle recovery or mobility.",
    "",
    "## Remaining Limitations",
    ""
]

for row in limitations:

    report.extend([
        "### " + row["limitation"],
        "",
        "- Status: " + row["status"],
        "- Evidence: " + row["evidence"],
        "- Remaining work: " + row["remaining_work"],
        ""
    ])

report.extend([
    "## Conclusion",
    "",
    "Recovery availability remains an unresolved research problem.",
    "No new recovery policy is approved for deployment.",
    "No real-world vehicle safety guarantee is established.",
    "",
    "This assessment documents existing results and does not",
    "perform additional optimization or simulation.",
    ""
])

report_path = (
    ROOT / "Documentation/v5/final_recovery_limitation_assessment.md"
)

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)


print("\n===== PREVIOUS EVIDENCE INTEGRITY =====")

for path, expected in protected.items():

    assert sha(path) == expected, path

print("[PASS] All assessment source evidence unchanged")

write_json(
    OUT / "source_hashes.json",
    {
        str(path.relative_to(ROOT)): expected
        for path, expected in protected.items()
    }
)

verification = {
    "completed_implementation_step": 98,
    "independent_live_trials_reviewed": live["completed_live_trials"],
    "matched_live_scenarios": live["matched_scenarios"],
    "live_control_steps": live["control_steps"],
    "baseline_route_progress": baseline_progress,
    "v4_route_progress": v4_progress,
    "v4_route_progress_difference_pp": difference_pp,
    "v4_live_inferiority_supported": True,
    "v5_offline_recovery_replays_reviewed": development["matched_offline_replays"],
    "v5_recovery_configurations_reviewed": development["new_recovery_configurations"],
    "feasible_v5_recovery_configurations": 0,
    "retained_recovery_policy": "frozen_v4",
    "predictive_improvement_supported": True,
    "recovery_availability_resolved": False,
    "recovery_limitation_documented": True,
    "future_recovery_research_protocol_prepared": True,
    "v5_live_recovery_superiority_established": False,
    "original_dynamic_simplex_reproduced": False,
    "new_simulations_executed": 0,
    "models_retrained": False,
    "new_policy_selected": False,
    "real_world_safety_certified": False,
    "assessment_source_artifacts_unchanged": True,
    "all_implementation_checks_passed": True
}

write_json(
    OUT / "verification.json",
    verification
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 98 FINAL RECOVERY ASSESSMENT COMPLETED")
print("=" * 65)
