import json
import hashlib

from pathlib import Path

import pandas as pd

ROOT = Path.cwd()

SOURCE = (
    ROOT /
    "Results/v5/literature_review/literature_screening_export.csv"
)

OUT = ROOT / "Results/v5/literature_screening"

OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "8c919deeadececbb37f054b6240c1c4cdd431a376280382b5145460ee03ac3ca"
)


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def load(path):

    return json.loads(
        Path(path).read_text()
    )


def save(path, data):

    Path(path).write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        )
    )


def verify(inventory):

    for name, expected in inventory.items():

        assert sha(ROOT / name) == expected, name


print("=" * 65)
print("LITERATURE SCREENING AND SHORTLISTING")
print("=" * 65)

print("\n===== PROTECTED RESEARCH VERIFICATION =====")

protected = load(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen = load(
    ROOT /
    "Results/v5/independent_prediction_protocol/frozen_artifacts.json"
)

verify(protected)
verify(frozen)

assert sha(SOURCE) == EXPECTED_HASH

print("[PASS] Uploaded literature database matched")
print("[PASS] Original research preserved")

papers = pd.read_csv(
    SOURCE
).fillna("")

assert len(papers) == 158

assert papers["doi"].nunique() == 158

assert papers["review_id"].is_unique

priority = {
    "LR-063": "Original Dynamic Simplex base paper",
    "LR-015": "Cross-modal sensor fault detection",
    "LR-001": "Safety-availability tradeoff",
    "LR-019": "Closed-loop recovery-aware driving",
    "LR-037": "Temporal cross-modal sensor fusion",
    "LR-042": "Fault-tolerant autonomous perception",
    "LR-031": "Adaptive multi-sensor fault tolerance",
    "LR-040": "Fault-tolerant tracking control",
    "LR-044": "Intermittent fault diagnosis",
    "LR-058": "Black-box Simplex runtime assurance",
    "LR-056": "Runtime safety assurance methodology",
    "LR-066": "Fault-tolerant sensor fusion positioning",
    "LR-069": "Survival-based failure prediction",
    "LR-076": "Sensor diagnosis and recovery information",
    "LR-078": "Intermittent fault state estimation",
    "LR-089": "Sensor fault resilience and availability",
    "LR-091": "Intermittent-fault predictive control",
    "LR-094": "Adaptive controller switching",
    "LR-119": "Foundational fault-tolerant perception",
    "LR-123": "Foundational vehicle sensor fault control"
}

reserve = {
    "LR-020": "Reliability-aware BEV fusion preprint",
    "LR-033": "Trust-aware sensor fusion preprint",
    "LR-026": "Cross-sensor recovery for intermittent failures",
    "LR-121": "Related fault-tolerant perception fusion study",
    "LR-073": "Temporal convolutional survival prediction",
    "LR-129": "Foundational runtime assurance framework"
}

assert len(priority) == 20
assert len(reserve) == 6

assert not set(priority).intersection(reserve)

assert set(priority).issubset(
    set(papers["review_id"])
)

assert set(reserve).issubset(
    set(papers["review_id"])
)

papers["screening_status"] = "not_prioritized"

papers["screening_reason"] = (
    "Not selected for initial targeted full-text review; "
    "not a formal full-text exclusion"
)

papers["review_stage"] = "metadata_screening_only"

papers["full_text_reviewed"] = False

papers["publication_status_check"] = "pending"

papers["full_text_acquisition_status"] = "pending"

for review_id, reason in priority.items():

    mask = papers["review_id"] == review_id

    papers.loc[
        mask,
        "screening_status"
    ] = "priority"

    papers.loc[
        mask,
        "screening_reason"
    ] = reason

for review_id, reason in reserve.items():

    mask = papers["review_id"] == review_id

    papers.loc[
        mask,
        "screening_status"
    ] = "reserve"

    papers.loc[
        mask,
        "screening_reason"
    ] = reason

papers.loc[
    papers["review_id"] == "LR-001",
    "publication_status_check"
] = "verify_future_issue_year_and_online_publication"

papers.loc[
    papers["review_id"] == "LR-063",
    "full_text_acquisition_status"
] = "user_supplied_base_paper_available_for_review"

papers["doi_url"] = (
    "https://doi.org/" + papers["doi"]
)

print("\n===== SELECTED PRIMARY REFERENCES =====")

shortlist = papers[
    papers["screening_status"] == "priority"
].copy()

shortlist["priority_order"] = shortlist[
    "review_id"
].map({
    review_id: index + 1
    for index, review_id in enumerate(priority)
})

shortlist = shortlist.sort_values(
    "priority_order"
)

reserves = papers[
    papers["screening_status"] == "reserve"
].copy()

print(
    shortlist[[
        "review_id",
        "year",
        "title",
        "screening_reason"
    ]].to_string(index=False)
)

papers.to_csv(
    OUT / "complete_screening_decisions.csv",
    index=False
)

shortlist.to_csv(
    OUT / "priority_papers.csv",
    index=False
)

reserves.to_csv(
    OUT / "reserve_papers.csv",
    index=False
)

links = shortlist[[
    "review_id",
    "title",
    "doi",
    "doi_url",
    "full_text_acquisition_status"
]]

links.to_csv(
    OUT / "paper_acquisition_links.csv",
    index=False
)

print("\n===== SCREENING DISTRIBUTION =====")

print(
    papers["screening_status"]
    .value_counts()
    .to_string()
)

abstract_count = int(
    papers["abstract_metadata"]
    .astype(str)
    .str.strip()
    .ne("")
    .sum()
)

assert abstract_count == 38

save(
    OUT / "screening_protocol.json",
    {
        "review_type": "targeted_literature_review",
        "screening_method": (
            "Title, available abstract and "
            "bibliographic relevance screening"
        ),
        "prioritization_performed_by":
            "AI-assisted academic screening",
        "priority_candidates": 20,
        "reserve_candidates": 6,
        "not_prioritized_candidates": 132,
        "full_text_exclusion_performed": False,
        "systematic_review_claim_allowed": False,
        "global_novelty_verified": False
    }
)

print("\n===== FINAL INTEGRITY VERIFICATION =====")

verify(protected)
verify(frozen)

assert sha(SOURCE) == EXPECTED_HASH

print("[PASS] Previous research unchanged")
print("[PASS] Original literature database unchanged")

report = {
    "completed_implementation_step": 94,
    "unique_literature_candidates": len(papers),
    "candidates_screened": len(papers),
    "candidates_with_abstract_metadata": abstract_count,
    "priority_candidates": len(shortlist),
    "reserve_candidates": len(reserves),
    "not_prioritized_candidates": 132,
    "formal_full_text_exclusions": 0,
    "original_base_paper_included": True,
    "future_issue_publication_requires_verification": True,
    "full_text_acquisition_completed": False,
    "full_text_literature_review_completed": False,
    "global_novelty_verified": False,
    "original_artifacts_unchanged": True,
    "all_implementation_checks_passed": True
}

save(
    OUT / "verification.json",
    report
)

print(json.dumps(report, indent=4))

print("=" * 65)
print("STEP 94 COMPLETED SUCCESSFULLY")
print("=" * 65)
