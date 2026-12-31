import csv
import json
import hashlib

from pathlib import Path

ROOT = Path.cwd()

OUT = ROOT / "Results/v5/novelty_assessment"

REVIEW = ROOT / "Results/v5/full_text_review"

PREDICTION = (
    ROOT / "Results/v5/independent_prediction_statistics"
    / "verification.json"
)

ASSESSMENT = (
    ROOT / "Results/v5/final_limitation_assessment"
    / "verification.json"
)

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


print("=" * 65)
print("RESEARCH GAP AND NOVELTY ASSESSMENT")
print("=" * 65)

print("\n===== VERIFYING RESEARCH EVIDENCE =====")

sources = [
    REVIEW / "verification.json",
    REVIEW / "reviewed_papers.csv",
    REVIEW / "priority_review_status.csv",
    REVIEW / "research_claim_boundaries.json",
    PREDICTION,
    ASSESSMENT
]

protected = {}

for path in sources:

    assert path.exists(), (
        "Missing research evidence: " + str(path)
    )

    protected[path] = sha(path)

    print("[PASS]", path.relative_to(ROOT))


review = read_json(
    REVIEW / "verification.json"
)

prediction = read_json(PREDICTION)

assessment = read_json(ASSESSMENT)

assert review["completed_implementation_step"] == 96

assert review["full_text_papers_reviewed"] == 5

assert review["verified_pdf_identities"] == 5

assert review["remaining_full_text_reviews"] == 15

assert review["all_implementation_checks_passed"]

with (REVIEW / "reviewed_papers.csv").open(
    encoding="utf-8-sig"
) as f:

    reviewed = list(csv.DictReader(f))

assert len(reviewed) == 5

review_ids = {
    row["review_id"]
    for row in reviewed
}

assert review_ids == {
    "LR-063",
    "LR-037",
    "LR-069",
    "LR-076",
    "LR-089"
}


print("\n===== VERIFYING PREDICTIVE IMPROVEMENT =====")

v5_ap = assessment["v5_average_precision"]
v4_ap = assessment["v4_average_precision"]

gain_pp = (v5_ap - v4_ap) * 100

lower = assessment["v5_vs_v4_ci_lower"]
upper = assessment["v5_vs_v4_ci_upper"]

assert assessment["predictive_improvement_supported"]

assert prediction[
    "independent_predictive_superiority_supported"
]

assert lower > 0

assert lower <= v5_ap - v4_ap <= upper

assert abs(
    gain_pp - assessment["v5_vs_v4_gain_pp"]
) < 0.000001

print("V4 average precision:", round(v4_ap, 6))
print("V5 average precision:", round(v5_ap, 6))
print("Improvement:", round(gain_pp, 6), "pp")
print("95% CI:", round(lower * 100, 4),
      "to", round(upper * 100, 4), "pp")


print("\n===== CREATING RESEARCH CONTRIBUTION MATRIX =====")

contributions = [
    {
        "contribution_id": "C01",
        "research_area": "Multi-modal sensor health management",
        "related_papers": "LR-063;LR-037",
        "prior_research": "Camera fault handling and cross-modal perception reconstruction",
        "proposed_extension": "Camera lidar and radar health monitoring with sensor-specific restoration",
        "evidence_status": "implemented",
        "claim_boundary": "Not a claim of first-ever multi-sensor framework"
    },
    {
        "contribution_id": "C02",
        "research_area": "Temporal failure recurrence prediction",
        "related_papers": "LR-063;LR-069",
        "prior_research": "Generative failure modelling and survival-based prediction",
        "proposed_extension": "History-aware cross-sensor recurrence prediction using a fixed forecast horizon",
        "evidence_status": "experimentally_evaluated",
        "claim_boundary": "Temporal failure prediction itself is not new"
    },
    {
        "contribution_id": "C03",
        "research_area": "Mixed-motion prediction training",
        "related_papers": "LR-069;LR-037",
        "prior_research": "Predictive modelling and evaluation across operating conditions",
        "proposed_extension": "Combined historical and mixed-motion sensor-health training",
        "evidence_status": "independently_validated",
        "claim_boundary": "Predictive gain demonstrated against frozen V4 on the defined test population"
    },
    {
        "contribution_id": "C04",
        "research_area": "Risk-aware sensor restoration",
        "related_papers": "LR-063;LR-076;LR-089",
        "prior_research": "Reverse switching fault compensation and dynamic fault-model reconstruction",
        "proposed_extension": "Individual sensor restoration controlled by predicted recurrence risk",
        "evidence_status": "partially_addressed",
        "claim_boundary": "V5 recovery availability and live superiority unresolved"
    },
    {
        "contribution_id": "C05",
        "research_area": "Generalization across temporal faults",
        "related_papers": "LR-063;LR-069",
        "prior_research": "Failure-dependent evaluation and predictive maintenance",
        "proposed_extension": "Evaluation across four independent synthetic fault families",
        "evidence_status": "partial_experimental_evidence",
        "claim_boundary": "Three of four families improve over V4 descriptively; universal generalization not established"
    },
    {
        "contribution_id": "C06",
        "research_area": "Independent statistical evaluation",
        "related_papers": "LR-063;LR-069",
        "prior_research": "Simulation experiments and predictive model comparisons",
        "proposed_extension": "Matched parent-level bootstrap evaluation with frozen model selection",
        "evidence_status": "validated_evaluation_protocol",
        "claim_boundary": "Research rigor contribution rather than a novel statistical method"
    },
    {
        "contribution_id": "C07",
        "research_area": "Recovery availability optimization",
        "related_papers": "LR-063;LR-089",
        "prior_research": "Safety performance balancing and availability degradation",
        "proposed_extension": "Optimization of restoration under safety constraints",
        "evidence_status": "unresolved",
        "claim_boundary": "No V5 recovery configuration passed every acceptance constraint"
    }
]

for row in contributions:

    related = set(
        row["related_papers"].split(";")
    )

    assert related.issubset(review_ids)

write_csv(
    OUT / "research_contribution_matrix.csv",
    contributions
)


print("\n===== CREATING CLAIM VALIDATION REGISTER =====")

claims = [
    {
        "claim": "V5 improves prediction average precision over frozen V4",
        "status": "supported",
        "evidence": str(round(gain_pp, 6)) + " percentage points",
        "publication_allowed": True
    },
    {
        "claim": "V5 improves every possible sensor fault family",
        "status": "not_supported",
        "evidence": "Only three of four evaluated families improve over V4 descriptively",
        "publication_allowed": False
    },
    {
        "claim": "The complete proposed V5 system outperforms original Dynamic Simplex",
        "status": "not_established",
        "evidence": "Original implementation not reproduced",
        "publication_allowed": False
    },
    {
        "claim": "V5 improves live autonomous vehicle recovery availability",
        "status": "not_established",
        "evidence": "No V5 recovery policy satisfies all development constraints",
        "publication_allowed": False
    },
    {
        "claim": "The framework is the first of its kind worldwide",
        "status": "not_established",
        "evidence": "Fifteen priority full-text reviews remain pending",
        "publication_allowed": False
    },
    {
        "claim": "The proposed framework guarantees real-world safety",
        "status": "not_established",
        "evidence": "Simulation-based study; no real-world certification",
        "publication_allowed": False
    }
]

write_csv(
    OUT / "research_claim_validation.csv",
    claims
)


print("\n===== GENERATING LITERATURE COVERAGE LIMITATIONS =====")

with (REVIEW / "priority_review_status.csv").open(
    encoding="utf-8-sig"
) as f:

    priority = list(csv.DictReader(f))

pending = [
    row for row in priority
    if row["status"] != "full_text_reviewed"
]

assert len(priority) == 20
assert len(pending) == 15

write_csv(
    OUT / "pending_novelty_review.csv",
    pending
)


print("\n===== PREPARING RESEARCH NOVELTY REPORT =====")

report = [
    "# Research Gap and Novelty Assessment",
    "",
    "## Proposed Project",
    "",
    "A Multi-Sensor Failure Prediction and Risk-Aware Recovery Framework for Autonomous Vehicles",
    "",
    "## Evidence Scope",
    "",
    "Five of twenty priority papers have been reviewed in full.",
    "The remaining fifteen priority papers require full-text review.",
    "The literature assessment is provisional.",
    "",
    "## Supported Predictive Contribution",
    "",
    "Frozen V4 average precision: {:.4f}".format(v4_ap),
    "V5 average precision: {:.4f}".format(v5_ap),
    "Improvement: {:.4f} percentage points.".format(gain_pp),
    "Paired 95% confidence interval: {:.4f} to {:.4f} percentage points.".format(
        lower * 100, upper * 100
    ),
    "",
    "## Candidate Research Contributions",
    ""
]

for row in contributions:

    report.extend([
        "### " + row["research_area"],
        "",
        "- Related literature: " + row["related_papers"],
        "- Prior research: " + row["prior_research"],
        "- Proposed extension: " + row["proposed_extension"],
        "- Evidence status: " + row["evidence_status"],
        "- Claim boundary: " + row["claim_boundary"],
        ""
    ])

report.extend([
    "## Unresolved Research Limitations",
    "",
    "- Incomplete priority full-text literature coverage.",
    "- Global novelty is not established.",
    "- Original Dynamic Simplex reproduction is incomplete.",
    "- V5 live recovery superiority is not established.",
    "- Recovery availability optimization is unresolved.",
    "- Real-world vehicle safety certification has not been performed.",
    "",
    "## Conclusion",
    "",
    "The strongest experimentally supported contribution is improved sensor fault recurrence prediction.",
    "The proposed integration may form a research contribution, subject to further literature review.",
    "No global first-of-its-kind or complete vehicle superiority claim is justified.",
    ""
])

report_path = (
    ROOT / "Documentation/v5/research_novelty_assessment.md"
)

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)


print("\n===== PREVIOUS EVIDENCE INTEGRITY =====")

for path, expected in protected.items():

    assert sha(path) == expected, path

print("[PASS] All assessment source files unchanged")

write_json(
    OUT / "source_hashes.json",
    {
        str(path.relative_to(ROOT)): expected
        for path, expected in protected.items()
    }
)

verification = {
    "completed_implementation_step": 97,
    "full_text_papers_reviewed": len(review_ids),
    "remaining_priority_papers": len(pending),
    "literature_coverage_percent": 25.0,
    "research_contributions_assessed": len(contributions),
    "scientific_claims_assessed": len(claims),
    "v4_average_precision": v4_ap,
    "v5_average_precision": v5_ap,
    "v5_vs_v4_improvement_pp": gain_pp,
    "v5_vs_v4_ci_lower_pp": lower * 100,
    "v5_vs_v4_ci_upper_pp": upper * 100,
    "predictive_improvement_supported": True,
    "research_novelty_assessment_completed": True,
    "novelty_assessment_provisional": True,
    "full_text_literature_review_completed": False,
    "global_novelty_verified": False,
    "original_dynamic_simplex_reproduced": False,
    "direct_original_system_superiority_established": False,
    "recovery_availability_resolved": False,
    "v5_live_recovery_superiority_established": False,
    "real_world_safety_certified": False,
    "models_retrained": False,
    "datasets_modified": False,
    "assessment_source_artifacts_unchanged": True,
    "all_implementation_checks_passed": True
}

write_json(
    OUT / "verification.json",
    verification
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 97 PROVISIONAL NOVELTY ASSESSMENT COMPLETED")
print("=" * 65)
