import json
import hashlib

from pathlib import Path

import pandas as pd

ROOT = Path.cwd()

SOURCE = ROOT / "Results/v4/literature/literature_candidates.csv"

OUT = ROOT / "Results/v5/literature_review"

OUT.mkdir(parents=True, exist_ok=True)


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
        json.dumps(data, indent=4)
    )


def verify(inventory):

    for name, expected in inventory.items():

        assert sha(ROOT / name) == expected, name


print("=" * 65)
print("LITERATURE DATABASE PREPARATION")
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

source_hash = sha(SOURCE)

print("[PASS] Original research preserved")

print("\n===== LOADING LITERATURE DATABASE =====")

papers = pd.read_csv(SOURCE).fillna("")

required = [
    "doi",
    "title",
    "authors",
    "year",
    "venue",
    "url",
    "abstract_metadata",
    "matched_queries"
]

assert all(
    column in papers.columns
    for column in required
)

papers["doi"] = (
    papers["doi"]
    .astype(str)
    .str.strip()
    .str.lower()
)

papers = papers[
    papers["doi"] != ""
].copy()

papers = papers.drop_duplicates(
    subset=["doi"]
)

papers["year"] = pd.to_numeric(
    papers["year"],
    errors="coerce"
).fillna(0).astype(int)

papers = papers.sort_values(
    ["year", "title"],
    ascending=[False, True]
).reset_index(drop=True)

papers.insert(
    0,
    "review_id",
    [
        f"LR-{i+1:03d}"
        for i in range(len(papers))
    ]
)

assert (
    papers["doi"] == "10.1145/3576841.3585934"
).sum() == 1

print("[PASS] Original base paper identified")

papers["screening_status"] = "pending"
papers["inclusion_decision"] = "pending"
papers["full_text_status"] = "pending"
papers["full_text_reviewed"] = False
papers["full_text_path"] = ""
papers["full_text_sha256"] = ""
papers["methodology"] = ""
papers["reported_results"] = ""
papers["reported_limitations"] = ""
papers["evidence_sections"] = ""
papers["comparison_with_proposed"] = ""
papers["novelty_assessment"] = "not_established"

base = (
    papers["doi"] == "10.1145/3576841.3585934"
)

papers.loc[base, "screening_status"] = "base_paper"
papers.loc[base, "inclusion_decision"] = "include"

register = OUT / "full_text_review_register.csv"

if register.exists():

    existing = pd.read_csv(register).fillna("")

    assert existing["doi"].tolist() == papers["doi"].tolist()

    print("[PASS] Existing review register preserved")

else:

    papers.to_csv(
        register,
        index=False
    )

columns = [
    "review_id",
    "doi",
    "title",
    "authors",
    "year",
    "venue",
    "url",
    "abstract_metadata",
    "matched_queries"
]

papers[columns].to_csv(
    OUT / "literature_screening_export.csv",
    index=False
)

print("\n===== RESEARCH THEME DISTRIBUTION =====")

themes = {}

for query_list in papers["matched_queries"]:

    for query in str(query_list).split(" | "):

        query = query.strip()

        if query:

            themes[query] = themes.get(query, 0) + 1

distribution = pd.DataFrame([
    {
        "research_theme": key,
        "candidate_records": value
    }
    for key, value in themes.items()
])

distribution.to_csv(
    OUT / "research_theme_distribution.csv",
    index=False
)

print(distribution.to_string(index=False))

print("\n===== PUBLICATION YEAR DISTRIBUTION =====")

print(
    papers["year"]
    .value_counts()
    .sort_index(ascending=False)
    .to_string()
)

protocol = {
    "review_type": "targeted_full_text_literature_review",
    "metadata_source": "previous_crossref_discovery",
    "review_topics": [
        "Multi-sensor failure prediction",
        "Failure recurrence modelling",
        "Cross-sensor dependencies",
        "Risk-aware recovery",
        "Runtime assurance",
        "Safety and availability tradeoff",
        "Independent predictive generalization"
    ],
    "full_text_required_for_review": True,
    "evidence_sections_required": True,
    "systematic_review_claim_allowed": False,
    "global_novelty_verified": False
}

save(
    OUT / "review_protocol.json",
    protocol
)

print("\n===== FINAL INTEGRITY VERIFICATION =====")

verify(protected)
verify(frozen)

assert sha(SOURCE) == source_hash

save(
    OUT / "source_hashes.json",
    {
        str(SOURCE.relative_to(ROOT)): source_hash
    }
)

current_register = pd.read_csv(register)

reviews_completed = int(
    current_register["full_text_reviewed"]
    .astype(str)
    .str.lower()
    .eq("true")
    .sum()
)

report = {
    "completed_implementation_step": 93,
    "unique_literature_candidates": len(papers),
    "research_themes": len(themes),
    "original_base_paper_identified": True,
    "review_register_created": True,
    "screening_export_created": True,
    "review_protocol_created": True,
    "full_text_reviews_recorded": reviews_completed,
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
print("STEP 93 COMPLETED SUCCESSFULLY")
print("=" * 65)
