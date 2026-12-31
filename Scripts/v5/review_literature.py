import csv
import json
import hashlib

from pathlib import Path

ROOT = Path.cwd()

OUT = ROOT / "Results/v5/full_text_review"

PDF_DIR = Path(
    "/mnt/a/Autonomous_Recovery_Research/"
    "Literature_Review/Full_Text"
)

ACQUISITION = (
    ROOT / "Results/v5/literature_acquisition"
    / "full_text_acquisition_register.csv"
)

PRIORITY = (
    ROOT / "Results/v5/literature_screening"
    / "priority_papers.csv"
)


def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


OUT.mkdir(parents=True, exist_ok=True)

protected = {
    ACQUISITION: sha(ACQUISITION),
    PRIORITY: sha(PRIORITY)
}

with PRIORITY.open(encoding="utf-8-sig") as f:
    priority = list(csv.DictReader(f))

assert len(priority) == 20

priority_by_id = {
    row["review_id"]: row
    for row in priority
}

reviews = [
    {
        "review_id": "LR-063",
        "doi": "10.1145/3576841.3585934",
        "pages": 10,
        "year": 2023,
        "sha256": "469886abb0f81d0dc51be85102c4c88b3dfe9f0e2bab5a42a3dab47842705c08",
        "methodology": "Dynamic Simplex, SMDP, surrogate models and MCTS",
        "evaluation": "CARLA, permanent and intermittent camera occlusion",
        "reported_result": "Bidirectional switching balances safety and performance in reported experiments",
        "research_extension": "Multi-modal sensor recurrence prediction and sensor-specific restoration",
        "remaining_limitation": "Exact original system reproduction and direct superiority not established",
        "source_sections": "Sections 3, 4 and 7",
        "direct_metric_comparison_valid": False
    },
    {
        "review_id": "LR-037",
        "doi": "10.3390/electronics14234663",
        "pages": 19,
        "year": 2025,
        "sha256": "33963ef0f55af0c8613608d2c2bf71920550b0f48203a0e316c91208647d854a",
        "methodology": "Cross-modal translation, temporal consistency and uncertainty-aware fusion",
        "evaluation": "KITTI-360, nuScenes and SPEED dataset",
        "reported_result": "Table 1: BEV mIoU 79.3 percent; 17 FPS",
        "research_extension": "Radar health monitoring and temporal recurrence prediction",
        "remaining_limitation": "No raw sensor reconstruction or comparable perception evaluation in V5",
        "source_sections": "Sections 4.1, 4.2 and 5; Table 1",
        "direct_metric_comparison_valid": False
    },
    {
        "review_id": "LR-069",
        "doi": "10.3390/fi15050153",
        "pages": 26,
        "year": 2023,
        "sha256": "b6686b0c4313d6aea8f3cce80e24531f524bcfdb0b98d494cbf93c86eec23bc2",
        "methodology": "Random survival forest and feature selection",
        "evaluation": "AI4I predictive maintenance dataset",
        "reported_result": "RSF C-index 0.9724",
        "research_extension": "Independent evaluation across multiple synthetic temporal fault families",
        "remaining_limitation": "C-index and average precision are not directly comparable",
        "source_sections": "Section 4.2; Table 4; Sections 6 and 7",
        "direct_metric_comparison_valid": False
    },
    {
        "review_id": "LR-076",
        "doi": "10.3390/machines10111088",
        "pages": 24,
        "year": 2022,
        "sha256": "70d2ea653a83b046935ecc5c88d5344f7431affc5cc6b3c05ce6b3786a5b9892",
        "methodology": "LSTM estimator, IMU fault diagnosis and fault compensation",
        "evaluation": "Quadrotor simulation with 59960 samples",
        "reported_result": "Simulation demonstrates fault compensation using estimated sensor information",
        "research_extension": "Prediction-based management of camera, lidar and radar health",
        "remaining_limitation": "Different application and no real vehicle validation",
        "source_sections": "Sections 5 and 6",
        "direct_metric_comparison_valid": False
    },
    {
        "review_id": "LR-089",
        "doi": "10.3390/s21020542",
        "pages": 16,
        "year": 2021,
        "sha256": "ae1bc3fe746f0c18b0bbaf00d19656394066ece72a6e55c18fc5d3b3fbb3f430",
        "methodology": "Dynamic fault model reconstruction",
        "evaluation": "Four-layer OpenStack cloud platform",
        "reported_result": "Weighted detection times: 10.95, 16.24, 23.22 and 31.55 seconds",
        "research_extension": "Risk-aware restoration and safety-availability assessment",
        "remaining_limitation": "Vehicle recovery availability optimization remains unresolved",
        "source_sections": "Sections 4.3, 4.4 and 5",
        "direct_metric_comparison_valid": False
    }
]

print("=" * 65)
print("FULL-TEXT LITERATURE REVIEW")
print("=" * 65)

print("\n===== VERIFYING REVIEWED PDF SOURCES =====")

for review in reviews:

    paper_id = review["review_id"]

    assert paper_id in priority_by_id

    assert (
        priority_by_id[paper_id]["doi"].lower().strip()
        == review["doi"].lower()
    )

    path = PDF_DIR / (paper_id + ".pdf")

    assert path.exists(), path

    assert sha(path) == review["sha256"], (
        "PDF differs from reviewed copy: " + paper_id
    )

    review["title"] = priority_by_id[paper_id]["title"]

    review["identity_verified"] = True

    review["review_status"] = "full_text_reviewed"

    print(
        "[PASS]", paper_id,
        "| Pages:", review["pages"],
        "| DOI and reviewed PDF verified"
    )


reviewed_ids = {
    row["review_id"]
    for row in reviews
}

status_rows = []

for row in priority:

    paper_id = row["review_id"]

    status_rows.append({
        "review_id": paper_id,
        "doi": row["doi"],
        "title": row["title"],
        "status": (
            "full_text_reviewed"
            if paper_id in reviewed_ids
            else "full_text_review_pending"
        )
    })


for filename, records in [
    ("reviewed_papers.csv", reviews),
    ("priority_review_status.csv", status_rows)
]:

    with (OUT / filename).open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)


print("\n===== PREPARING RESEARCH CLAIM BOUNDARIES =====")

boundaries = {
    "multi_sensor_health_monitoring": "implemented",
    "temporal_recurrence_prediction": "implemented",
    "independent_predictive_improvement": "supported",
    "prediction_fault_family_generalization": "partial_evidence",
    "risk_aware_restoration": "partially_addressed",
    "recovery_availability_optimization": "unresolved",
    "raw_sensor_reconstruction": "not_implemented",
    "original_dynamic_simplex_reproduction": False,
    "direct_original_system_superiority": False,
    "v5_live_vehicle_superiority": False,
    "real_world_safety_certified": False,
    "global_novelty_verified": False
}

write_json(
    OUT / "research_claim_boundaries.json",
    boundaries
)


report = [
    "# Full-Text Literature Review",
    "",
    "## Scope",
    "",
    "Five of twenty priority papers reviewed.",
    "Remaining fifteen papers require full-text review.",
    ""
]

for review in reviews:

    report.extend([
        "## " + review["title"],
        "",
        "- DOI: " + review["doi"],
        "- Year: " + str(review["year"]),
        "- Methodology: " + review["methodology"],
        "- Evaluation: " + review["evaluation"],
        "- Reported findings: " + review["reported_result"],
        "- Research extension: " + review["research_extension"],
        "- Limitation: " + review["remaining_limitation"],
        "- Evidence: " + review["source_sections"],
        ""
    ])

report.extend([
    "## Scientific limitations",
    "",
    "Metrics from different studies are not directly comparable.",
    "Publication claims have not been independently reproduced.",
    "Global novelty has not been established.",
    "The literature review remains incomplete.",
    ""
])

(
    ROOT / "Documentation/v5/full_text_literature_review.md"
).write_text(
    "\n".join(report),
    encoding="utf-8"
)


print("\n===== PREVIOUS EVIDENCE INTEGRITY =====")

for path, expected in protected.items():

    assert sha(path) == expected, path

print("[PASS] Screening and acquisition records unchanged")

write_json(
    OUT / "review_source_hashes.json",
    {
        str(path.relative_to(ROOT)): expected
        for path, expected in protected.items()
    }
)

verification = {
    "completed_implementation_step": 96,
    "priority_papers": 20,
    "full_text_papers_reviewed": len(reviews),
    "verified_pdf_identities": len(reviews),
    "reviewed_pdf_pages": sum(
        row["pages"] for row in reviews
    ),
    "remaining_full_text_reviews": (
        len(priority) - len(reviews)
    ),
    "base_paper_reviewed": True,
    "literature_coverage_percent": 25.0,
    "available_full_text_review_completed": True,
    "full_text_literature_review_completed": False,
    "direct_cross_study_superiority_claimed": False,
    "global_novelty_verified": False,
    "recovery_availability_resolved": False,
    "models_retrained": False,
    "datasets_modified": False,
    "review_input_artifacts_unchanged": True,
    "all_implementation_checks_passed": True
}

write_json(
    OUT / "verification.json",
    verification
)

print("\n===== FINAL VERIFICATION =====")
print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 96 AVAILABLE FULL-TEXT REVIEW COMPLETED")
print("=" * 65)
