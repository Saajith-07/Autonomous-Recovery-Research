import csv
import json
import hashlib

from pathlib import Path

ROOT = Path.cwd()

OUT = ROOT / "Results/v5_extension/final_novelty_assessment"

DOC = ROOT / "Documentation/v5_extension"

OUT.mkdir(parents=True, exist_ok=True)

DOC.mkdir(parents=True, exist_ok=True)

sources = {}


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load(path):

    path = Path(path)

    sources[str(path.relative_to(ROOT))] = sha(path)

    return json.loads(path.read_text())


def find_step(folder, step):

    matches = []

    for path in folder.rglob("verification.json"):

        data = json.loads(path.read_text())

        if str(data.get(
            "completed_implementation_step"
        )) == str(step):

            matches.append(path)

    assert len(matches) == 1, (
        "Unexpected verification file count",
        step,
        [str(path) for path in matches]
    )

    return load(matches[0])


def write_csv(path, rows):

    assert rows

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


print("=" * 65)
print("STEP 120: FINAL EVIDENCE-BASED NOVELTY ASSESSMENT")
print("=" * 65)

print("\n===== VERIFYING PREDICTIVE RESEARCH EVIDENCE =====")

prediction = find_step(
    ROOT / "Results/v5",
    "89E"
)

assert prediction[
    "independent_predictive_superiority_supported"
]

assert prediction["independent_parents"] == 30

assert prediction["matched_prediction_targets"] == 270433

assert prediction["primary_ci_lower"] > 0

print("[PASS] Independent V5 predictive improvement verified")

print("\n===== VERIFYING REFERENCE IMPLEMENTATION =====")

reference = find_step(
    ROOT / "Results/v5_extension",
    106
)

assert reference["development_validation_completed"]

assert reference["reference_worker_implemented"]

assert not reference[
    "exact_original_dynamic_simplex_reproduced"
]

print("[PASS] Reference implementation evidence verified")

print("\n===== VERIFYING RECOVERY OPTIMIZATION =====")

adaptive = find_step(
    ROOT / "Results/v5_extension",
    109
)

selective = find_step(
    ROOT / "Results/v5_extension",
    113
)

assert adaptive["feasible_candidates"] == 0

assert selective["feasible_candidates"] == 0

assert not selective["recovery_availability_resolved"]

assert not selective["acceptance_constraints_relaxed"]

print("[PASS] Rejected recovery configurations preserved")

print("\n===== VERIFYING INDEPENDENT LIVE STATISTICS =====")

live = load(
    ROOT /
    "Results/v5_extension/reference_live_statistics/"
    "verification.json"
)

assert live["completed_implementation_step"] == 118

assert live["all_statistical_checks_passed"]

assert live["independent_live_trials"] == 168

assert live["matched_scenarios"] == 56

assert live["v4_route_progress_inferiority_supported"]

assert not live["v4_reference_superiority_established"]

assert not live["optimized_v5_recovery_included"]

print("[PASS] Independent reference comparison verified")

print("\n===== VERIFYING LITERATURE REVIEW CLOSURE =====")

literature = load(
    ROOT /
    "Results/v5_extension/literature_review/"
    "closure_verification.json"
)

assert literature["partial_review_closure_completed"]

assert literature["full_text_papers_reviewed"] == 6

assert literature["remaining_full_text_reviews"] == 14

assert not literature["global_novelty_verified"]

review_path = (
    ROOT /
    "Results/v5_extension/literature_review/"
    "reviewed_papers.csv"
)

sources[str(review_path.relative_to(ROOT))] = sha(
    review_path
)

with review_path.open() as file:

    papers = list(csv.DictReader(file))

assert len(papers) == 6

assert all(
    str(row["identity_verified"]).lower() == "true"
    for row in papers
)

reviewed_ids = {
    row["review_id"] for row in papers
}

assert "LR-063" in reviewed_ids
assert "LR-056" in reviewed_ids

print("[PASS] Six verified full-text reviews confirmed")

print("\n===== VERIFYING FROZEN ANALYSIS SOURCE EVIDENCE =====")

for path in [
    ROOT /
    "Results/v5_extension/reference_live_statistics/"
    "source_hashes.json",
    ROOT /
    "Results/v5_extension/literature_review/"
    "closure_source_hashes.json"
]:

    manifest = load(path)

    for name, expected in manifest.items():

        assert sha(ROOT / name) == expected, name

print("[PASS] Source evidence unchanged")

prediction_gain = prediction[
    "improvement_percentage_points"
]

prediction_lower = prediction[
    "primary_ci_lower"
] * 100

prediction_upper = prediction[
    "primary_ci_upper"
] * 100

live_difference = live[
    "primary_difference_pp"
]

live_lower = live[
    "primary_ci_lower_pp"
]

live_upper = live[
    "primary_ci_upper_pp"
]

v4_ap = prediction[
    "v4_average_precision"
] * 100

v5_ap = prediction[
    "v5_average_precision"
] * 100

print("\n===== BUILDING RESEARCH CONTRIBUTION MATRIX =====")

contributions = [
    {
        "contribution_id": "C01",
        "contribution": (
            "Multi-modal history-aware sensor failure "
            "recurrence prediction"
        ),
        "related_reviewed_papers": "LR-063; LR-037; LR-069",
        "established_related_concepts": (
            "Historical failure modeling, cross-modal "
            "fusion and failure prediction"
        ),
        "project_specific_extension": (
            "Combined sensor-history and cross-modality "
            "features for camera, lidar and radar recurrence"
        ),
        "evidence": (
            "Frozen V5 predictor evaluated on "
            "270433 matched independent prediction targets"
        ),
        "assessment": "Implemented and independently evaluated",
        "global_novelty_established": False
    },
    {
        "contribution_id": "C02",
        "contribution": (
            "Mixed-motion predictive generalization"
        ),
        "related_reviewed_papers": "LR-037; LR-069",
        "established_related_concepts": (
            "Temporal consistency and predictive "
            "generalization"
        ),
        "project_specific_extension": (
            "Combined historical and mixed-motion training "
            "with fresh parent-level independent evaluation"
        ),
        "evidence": (
            "Average precision {:.4f}% versus {:.4f}%; "
            "gain {:.4f} pp; paired 95% CI "
            "[{:.4f}, {:.4f}] pp"
        ).format(
            v5_ap,
            v4_ap,
            prediction_gain,
            prediction_lower,
            prediction_upper
        ),
        "assessment": "Independent predictive improvement supported",
        "global_novelty_established": False
    },
    {
        "contribution_id": "C03",
        "contribution": (
            "Sensor-specific risk-aware quarantine and restoration"
        ),
        "related_reviewed_papers": (
            "LR-063; LR-076; LR-089; LR-056"
        ),
        "established_related_concepts": (
            "Fault compensation, safety switching, "
            "hardware fault monitoring and resilience"
        ),
        "project_specific_extension": (
            "Individual camera, lidar and radar health "
            "management with three supervisory modes"
        ),
        "evidence": (
            "Development replays and independent "
            "closed-loop simulation"
        ),
        "assessment": (
            "Implemented; operational availability "
            "superiority not established"
        ),
        "global_novelty_established": False
    },
    {
        "contribution_id": "C04",
        "contribution": (
            "Constraint-preserving adaptive recovery optimization"
        ),
        "related_reviewed_papers": (
            "LR-063; LR-089; LR-056"
        ),
        "established_related_concepts": (
            "Safety-performance balancing and "
            "adaptive supervisory decisions"
        ),
        "project_specific_extension": (
            "Dual-model risk assessment, recurrence "
            "dwell and selective fallback rescue"
        ),
        "evidence": (
            "26 adaptive and 8 selective candidates; "
            "no candidate passed every development constraint"
        ),
        "assessment": (
            "Negative optimization result; "
            "no deployable improvement selected"
        ),
        "global_novelty_established": False
    },
    {
        "contribution_id": "C05",
        "contribution": (
            "Dynamic Simplex-inspired reference reimplementation"
        ),
        "related_reviewed_papers": "LR-063; LR-056",
        "established_related_concepts": (
            "Dynamic Simplex, stochastic planning, "
            "MCTS and reverse switching"
        ),
        "project_specific_extension": (
            "Shared telemetry interface and "
            "joint observable sensor transition model"
        ),
        "evidence": (
            "330924 fitted transitions; 224 validation "
            "fault episodes; 56 independent reference live trials"
        ),
        "assessment": (
            "Reference baseline implemented; exact "
            "original reproduction not established"
        ),
        "global_novelty_established": False
    },
    {
        "contribution_id": "C06",
        "contribution": (
            "Independent matched closed-loop recovery comparison"
        ),
        "related_reviewed_papers": "LR-063; LR-056",
        "established_related_concepts": (
            "Simulation-based safety and performance evaluation"
        ),
        "project_specific_extension": (
            "Matched fault schedules, clustered geometry "
            "analysis and preserved negative outcomes"
        ),
        "evidence": (
            "168 final trials; 56 matched scenarios; "
            "V4 minus reference {:.4f} pp; "
            "95% CI [{:.4f}, {:.4f}] pp"
        ).format(
            live_difference,
            live_lower,
            live_upper
        ),
        "assessment": (
            "V4 route-progress inferiority statistically supported"
        ),
        "global_novelty_established": False
    },
    {
        "contribution_id": "C07",
        "contribution": (
            "Reproducible research evidence and "
            "interactive fault analysis dashboard"
        ),
        "related_reviewed_papers": "LR-063; LR-056",
        "established_related_concepts": (
            "Runtime assurance evaluation and "
            "experimental visualization"
        ),
        "project_specific_extension": (
            "Integrated evidence dashboards, artifact "
            "hashing and interactive telemetry fault experiments"
        ),
        "evidence": (
            "Preserved V3/V5 research dashboards "
            "and verified research archives"
        ),
        "assessment": (
            "Engineering contribution; not an "
            "independent scientific novelty claim"
        ),
        "global_novelty_established": False
    }
]

write_csv(
    OUT / "research_contribution_matrix.csv",
    contributions
)

claims = [
    {
        "claim": "V5 predictor improves independent average precision over frozen V4",
        "supported": True,
        "scope": "Evaluated synthetic telemetry fault distributions",
        "evidence": (
            "Gain {:.4f} pp; 95% CI [{:.4f}, {:.4f}] pp"
        ).format(
            prediction_gain,
            prediction_lower,
            prediction_upper
        )
    },
    {
        "claim": "V4 has lower route progress than the Dynamic Simplex-inspired reference",
        "supported": True,
        "scope": "Fresh matched CARLA experiment",
        "evidence": (
            "Difference {:.4f} pp; 95% CI [{:.4f}, {:.4f}] pp"
        ).format(
            live_difference,
            live_lower,
            live_upper
        )
    },
    {
        "claim": "V4 passes the specified observed safety gate",
        "supported": live["v4_observed_safety_gate_passed"],
        "scope": "Evaluated live trials only",
        "evidence": "Observed collision and faulty-sensor trust criteria"
    },
    {
        "claim": "Recovery availability optimization is resolved",
        "supported": False,
        "scope": "Not established",
        "evidence": "No feasible adaptive or selective candidate"
    },
    {
        "claim": "Independent live V5 recovery superiority",
        "supported": False,
        "scope": "Not evaluated with an accepted optimized V5 policy",
        "evidence": "Development acceptance gate not passed"
    },
    {
        "claim": "Exact original Dynamic Simplex reproduction",
        "supported": False,
        "scope": "Reference-inspired implementation only",
        "evidence": "Original controller and VAE checkpoints unavailable"
    },
    {
        "claim": "Global research novelty",
        "supported": False,
        "scope": "Provisional assessment",
        "evidence": "6 of 20 priority papers fully reviewed"
    },
    {
        "claim": "Real-world autonomous vehicle safety certification",
        "supported": False,
        "scope": "Simulation-based research",
        "evidence": "No physical vehicle or formal certification evidence"
    }
]

write_csv(
    OUT / "research_claim_validation.csv",
    claims
)

limitations = [
    {
        "limitation": "Predictive performance and generalization",
        "status": "Improved within evaluated simulation scope",
        "evidence": "Independent V5 average precision improvement"
    },
    {
        "limitation": "Universal fault-family superiority",
        "status": "Partially addressed",
        "evidence": "Improvement in three of four families versus V4"
    },
    {
        "limitation": "Recovery availability optimization",
        "status": "Unresolved",
        "evidence": "34 adaptive and selective candidates rejected"
    },
    {
        "limitation": "Original Dynamic Simplex reproduction",
        "status": "Partially addressed",
        "evidence": "Reference reimplementation evaluated; exact reproduction unavailable"
    },
    {
        "limitation": "Independent V4 closed-loop experiments",
        "status": "Completed",
        "evidence": "168 matched final reference comparison trials"
    },
    {
        "limitation": "Independent live V5 recovery superiority",
        "status": "Unresolved",
        "evidence": "No accepted optimized recovery configuration"
    },
    {
        "limitation": "Global research novelty verification",
        "status": "Provisional",
        "evidence": "6 of 20 priority papers reviewed"
    },
    {
        "limitation": "Conference manuscript approval and formatting",
        "status": "Pending Step 121",
        "evidence": "Author and venue requirements pending"
    },
    {
        "limitation": "Real-world safety certification",
        "status": "Not established",
        "evidence": "Simulation and telemetry-level synthetic faults only"
    }
]

write_csv(
    OUT / "final_limitation_status.csv",
    limitations
)

report = """# Final Evidence-Based Research Novelty Assessment

## Official research title

A Multi-Sensor Failure Prediction and Risk-Aware
Recovery Framework for Autonomous Vehicles

## Supported predictive contribution

The combined V5 predictor achieved average precision
of {:.4f}% against {:.4f}% for frozen V4.

The independently evaluated gain was {:.4f} percentage
points, with a paired 95% confidence interval of
[{:.4f}, {:.4f}] percentage points.

The evidence supports predictive improvement within
the evaluated simulated fault distributions.

## Independent recovery comparison

The Dynamic Simplex-inspired reference was implemented
and evaluated in matched closed-loop CARLA experiments.

The V4 minus reference route-progress difference was
{:.4f} percentage points, with a paired 95% confidence
interval of [{:.4f}, {:.4f}] percentage points.

The proposed V4 system demonstrated statistically
supported route-progress inferiority.

Recovery availability optimization remains unresolved.

## Novelty positioning

The project-specific contribution is the integration
and evaluation of multi-modal recurrence prediction,
sensor-specific supervision, mixed-motion generalization,
and matched recovery experiments.

Existing literature already establishes Simplex
runtime assurance, bidirectional switching, stochastic
planning, hardware fault monitoring and fault prediction.

These concepts must not individually be presented
as original inventions of the proposed project.

## Literature limitation

Six of twenty priority papers were reviewed in full.
Fourteen papers remain pending because the available
acquisition process did not obtain their full texts.

Global research novelty is not established.

## Research claim boundaries

- No claim of exact Dynamic Simplex reproduction.
- No claim of direct superiority over the original paper.
- No claim of optimized V5 live recovery superiority.
- No claim of real-world safety certification.
- No guarantee of conference acceptance.

The research is an empirical simulation-based study
with supported predictive improvement and an unresolved
recovery availability tradeoff.
""".format(
    v5_ap,
    v4_ap,
    prediction_gain,
    prediction_lower,
    prediction_upper,
    live_difference,
    live_lower,
    live_upper
)

(DOC / "final_novelty_assessment.md").write_text(
    report
)

print("\n===== FINAL SOURCE INTEGRITY VERIFICATION =====")

for name, expected in sources.items():

    assert sha(ROOT / name) == expected, name

(OUT / "source_hashes.json").write_text(
    json.dumps(sources, indent=4)
)

result = {
    "completed_implementation_step": 120,
    "research_contributions_assessed": len(contributions),
    "scientific_claims_assessed": len(claims),
    "limitations_assessed": len(limitations),
    "full_text_papers_reviewed": 6,
    "remaining_full_text_reviews": 14,
    "literature_coverage_percent": 30.0,
    "v5_average_precision": prediction["v5_average_precision"],
    "v4_average_precision": prediction["v4_average_precision"],
    "v5_predictive_improvement_pp": prediction_gain,
    "predictive_improvement_supported": True,
    "dynamic_simplex_reference_implemented": True,
    "reference_live_evaluation_completed": True,
    "reference_live_trials": live["independent_live_trials"],
    "v4_reference_route_progress_difference_pp": live_difference,
    "v4_reference_inferiority_supported": True,
    "v4_observed_safety_gate_passed": live[
        "v4_observed_safety_gate_passed"
    ],
    "original_dynamic_simplex_reproduced": False,
    "direct_original_system_superiority_established": False,
    "recovery_availability_resolved": False,
    "v5_live_recovery_superiority_established": False,
    "global_novelty_verified": False,
    "novelty_assessment_provisional": True,
    "final_evidence_based_novelty_assessment_completed": True,
    "conference_manuscript_approval_pending": True,
    "real_world_safety_certified": False,
    "models_retrained": False,
    "new_simulations_executed": 0,
    "source_evidence_unchanged": True,
    "all_assessment_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(result, indent=4)
)

print("[PASS] Research contributions documented")
print("[PASS] Scientific claim boundaries verified")
print("[PASS] Outstanding limitations documented")
print("[PASS] Previous research evidence unchanged")

print(json.dumps(result, indent=4))

print("=" * 65)
print("STEP 120 COMPLETED SUCCESSFULLY")
print("=" * 65)
