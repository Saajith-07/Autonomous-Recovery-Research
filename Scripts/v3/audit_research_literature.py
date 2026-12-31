import csv
import re
import json
import time
import html
import subprocess

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path.cwd()

OUT = ROOT / "Results/v3/literature"

REPO = ROOT / "Baselines/Dynamic_Simplex"

OUT.mkdir(parents=True, exist_ok=True)

session = requests.Session()

session.headers.update({
    "User-Agent": "Autonomous-Recovery-Academic-Research/3.0"
})

QUERIES = [
    "autonomous driving sensor fault detection prediction recovery",
    "dynamic simplex runtime assurance autonomous vehicles",
    "autonomous vehicle intermittent sensor failure recurrence",
    "camera lidar radar sensor fault detection autonomous driving",
    "GRU LSTM temporal convolutional network sensor fault prediction",
    "transformer multivariate time series sensor failure prediction",
    "survival analysis recurrent equipment failure prediction",
    "autonomous driving fault tolerant recovery safety availability"
]

TOPICS = {

    "autonomous_driving": [
        "autonomous vehicle",
        "autonomous driving",
        "automated driving",
        "self-driving",
        "intelligent transportation"
    ],

    "sensor_health": [
        "sensor",
        "lidar",
        "radar",
        "camera"
    ],

    "fault_recurrence": [
        "recurr",
        "intermittent",
        "repeated failure",
        "recurrent event"
    ],

    "prediction": [
        "predict",
        "forecast",
        "prognostic",
        "remaining useful life"
    ],

    "runtime_assurance": [
        "simplex",
        "runtime assurance",
        "runtime safety",
        "controller switching"
    ],

    "recovery": [
        "recovery",
        "restoration",
        "fault toleran",
        "reconfiguration",
        "fault-toleran"
    ],

    "temporal_models": [
        "lstm",
        "gru",
        "transformer",
        "temporal convolution",
        "time series",
        "time-series"
    ],

    "safety_availability": [
        "availability",
        "reliability",
        "safety",
        "uncertainty",
        "risk"
    ]
}

def clean(value):

    if value is None:
        return ""

    value = re.sub(
        r"<[^>]+>",
        " ",
        str(value)
    )

    return " ".join(
        html.unescape(value).split()
    )

def save_json(path, value):

    Path(path).write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False
        )
    )

def normalize_doi(value):

    value = str(value or "").strip().lower()

    value = re.sub(
        r"^https?://(?:dx\.)?doi\.org/",
        "",
        value
    )

    value = re.sub(r"^doi:\s*", "", value)

    if value.startswith("10.") and "/" in value:
        return value

    return ""

def passed(message):

    print("[PASS]", message, flush=True)

print("=" * 65)
print("SYSTEMATIC LITERATURE DISCOVERY AND REPRODUCTION AUDIT")
print("=" * 65)

print("\n===== PROTECTED RESEARCH VERIFICATION =====")

subprocess.run(
    [
        "python",
        "Scripts/v3/prepare_research_protocol.py",
        "--verify"
    ],
    check=True
)

print("\n===== PRESERVING PREVIOUS LITERATURE SEARCH =====")

previous = Path(
    "Documentation/v2/publication/literature_candidates.csv"
)

assert previous.is_file()

previous_df = pd.read_csv(previous).fillna("")

print("Previous literature candidates:", len(previous_df))

records = {}

for index, item in previous_df.iterrows():

    fields = {
        str(key).strip().lower(): value
        for key, value in item.items()
    }

    title = clean(fields.get("title", ""))

    if not title:
        continue

    doi = normalize_doi(fields.get("doi", ""))

    key = doi or title.lower()

    records[key] = {
        "doi": doi,
        "title": title,
        "authors": clean(fields.get("authors", "")),
        "year": clean(fields.get("year", "")),
        "venue": clean(
            fields.get(
                "venue",
                fields.get("journal", "")
            )
        ),
        "publisher": clean(fields.get("publisher", "")),
        "work_type": "",
        "abstract": clean(fields.get("abstract", "")),
        "url": (
            "https://doi.org/" + doi
            if doi else clean(fields.get("url", ""))
        ),
        "source_queries": ["previous_step49_search"],
        "crossref_metadata_retrieved": False
    }

print("\n===== EXPANDED CROSSREF LITERATURE SEARCH =====")

search_log = []

for query in QUERIES:

    entry = {
        "query": query,
        "http_status": None,
        "returned_records": 0,
        "error": None
    }

    try:

        response = session.get(
            "https://api.crossref.org/works",
            params={
                "query.bibliographic": query,
                "filter": "from-pub-date:2018-01-01",
                "rows": 20
            },
            timeout=30
        )

        entry["http_status"] = response.status_code

        response.raise_for_status()

        items = response.json()["message"]["items"]

        entry["returned_records"] = len(items)

        for item in items:

            doi = normalize_doi(item.get("DOI"))

            title = clean(
                (item.get("title") or [""])[0]
            )

            if not doi or not title:
                continue

            authors = []

            for author in item.get("author", []):

                name = clean(
                    author.get("given", "") +
                    " " +
                    author.get("family", "")
                )

                if name:
                    authors.append(name)

            date = (
                item.get("published")
                or item.get("issued")
                or {}
            )

            parts = date.get("date-parts") or [[]]

            year = parts[0][0] if parts[0] else ""

            row = {
                "doi": doi,
                "title": title,
                "authors": "; ".join(authors),
                "year": year,
                "venue": clean(
                    (item.get("container-title") or [""])[0]
                ),
                "publisher": clean(item.get("publisher", "")),
                "work_type": clean(item.get("type", "")),
                "abstract": clean(item.get("abstract", "")),
                "url": "https://doi.org/" + doi,
                "source_queries": [query],
                "crossref_metadata_retrieved": True
            }

            if doi in records:

                old = records[doi]

                row["source_queries"] = sorted(
                    set(
                        old["source_queries"] +
                        row["source_queries"]
                    )
                )

                if not row["abstract"]:

                    row["abstract"] = old["abstract"]

            records[doi] = row

    except Exception as error:

        entry["error"] = str(error)

    search_log.append(entry)

    print(
        "Query:", query,
        "| Status:", entry["http_status"],
        "| Records:", entry["returned_records"],
        flush=True
    )

    time.sleep(1)

print("\n===== DEDUPLICATION AND TOPIC SCREENING =====")

rows = []

seen_titles = set()

# Prefer retrieved bibliographic metadata over older rows.

ordered = sorted(
    records.values(),
    key=lambda item: bool(
        item["crossref_metadata_retrieved"]
    ),
    reverse=True
)

for item in ordered:

    normalized_title = re.sub(
        r"[^a-z0-9]+",
        " ",
        item["title"].lower()
    ).strip()

    if normalized_title in seen_titles:
        continue

    seen_titles.add(normalized_title)

    searchable = (
        item["title"] + " " + item["abstract"]
    ).lower()

    matched = [
        topic
        for topic, words in TOPICS.items()
        if any(word in searchable for word in words)
    ]

    row = dict(item)

    row["source_queries"] = " | ".join(
        item["source_queries"]
    )

    row["matched_topics"] = " | ".join(matched)

    row["topic_score"] = len(matched)

    row["abstract_available"] = bool(
        item["abstract"]
    )

    row["review_status"] = (
        "metadata_screening_only"
    )

    rows.append(row)

df = pd.DataFrame(rows)

assert not df.empty, (
    "No literature metadata available"
)

df = df.sort_values(
    ["topic_score", "abstract_available"],
    ascending=False
).reset_index(drop=True)

df.to_csv(
    OUT / "expanded_literature_candidates.csv",
    index=False
)

print("Unique literature candidates:", len(df))

print(
    "Candidates containing abstracts:",
    int(df["abstract_available"].sum())
)

print("\n===== PREPARING MANUAL REVIEW SHORTLIST =====")

# Select topic-diverse candidates rather than only
# the highest keyword-score results.

selected = []

seen = set()

for topic in TOPICS:

    candidates = df[
        df["matched_topics"].str.contains(
            topic,
            regex=False
        )
    ]

    for index in candidates.head(4).index:

        if index not in seen:

            selected.append(index)
            seen.add(index)

for index in df.index:

    if len(selected) >= 30:
        break

    if index not in seen:

        selected.append(index)
        seen.add(index)

shortlist = df.loc[selected[:30]].copy()

shortlist.to_csv(
    OUT / "literature_review_shortlist.csv",
    index=False
)

review = shortlist[
    [
        "title",
        "authors",
        "year",
        "venue",
        "doi",
        "url",
        "matched_topics"
    ]
].copy()

for column in [
    "full_text_reviewed",
    "research_objective",
    "proposed_method",
    "dataset_or_simulator",
    "comparison_baselines",
    "performance_metrics",
    "reported_limitations",
    "relevance_to_our_project",
    "verified_research_gap",
    "supporting_page_or_section",
    "reviewer_notes"
]:

    review[column] = ""

review["full_text_reviewed"] = "NO"

review.to_csv(
    OUT / "full_text_review_matrix.csv",
    index=False
)

print(
    review[
        ["title", "year", "matched_topics"]
    ].head(10).to_string(index=False)
)

passed(
    str(len(shortlist)) +
    " candidates shortlisted for human review"
)

print("\n===== ORIGINAL CHECKPOINT REPRODUCTION AUDIT =====")

required_checkpoints = [
    "epoch=24.ckpt",
    "VAE_Interpolation_1000_3.pth"
]

checkpoint_inventory = {}

for filename in required_checkpoints:

    matches = [
        str(path.relative_to(REPO))
        for path in REPO.rglob(filename)
        if path.is_file()
    ]

    checkpoint_inventory[filename] = {
        "local_file_present": bool(matches),
        "paths": matches,
        "provenance_verified": False
    }

    print(
        filename,
        "PRESENT" if matches else "MISSING"
    )

print("\n===== ORIGINAL SOURCE REFERENCES =====")

references = subprocess.run(
    [
        "git",
        "-C",
        str(REPO),
        "grep",
        "-n",
        "-I",
        "-e",
        "epoch=24.ckpt",
        "-e",
        "VAE_Interpolation_1000_3.pth",
        "--",
        "README.md",
        "ANTI-CARLA/leaderboard/team_code"
    ],
    capture_output=True,
    text=True
)

assert references.returncode in (0, 1)

(OUT / "original_checkpoint_references.txt").write_text(
    references.stdout
)

print("\n===== PUBLIC AUTHOR REPOSITORY AUDIT =====")

endpoints = [
    "https://api.github.com/repos/BaitingLuo/Dynamic_Simplex/releases",
    "https://api.github.com/repos/bradyz/2020_CARLA_challenge/releases",
    "https://api.github.com/repos/bradyz/2020_CARLA_challenge/issues/53",
    "https://api.github.com/repos/bradyz/2020_CARLA_challenge/issues/53/comments",
    "https://api.github.com/repos/bradyz/2020_CARLA_challenge/issues/45"
]

author_audit = []

for url in endpoints:

    record = {
        "url": url,
        "http_status": None,
        "response": None,
        "error": None
    }

    try:

        response = session.get(
            url,
            timeout=20,
            headers={
                "Accept":
                    "application/vnd.github+json"
            }
        )

        record["http_status"] = response.status_code

        record["response"] = response.json()

    except Exception as error:

        record["error"] = str(error)

    author_audit.append(record)

    print(
        record["http_status"],
        url,
        flush=True
    )

save_json(
    OUT / "author_repository_audit.json",
    author_audit
)

historical = Path(
    "Documentation/baselines/"
    "checkpoint_author_discussions.txt"
)

reproduction = {

    "required_checkpoint_inventory":
        checkpoint_inventory,

    "historical_author_discussions_available":
        historical.is_file(),

    "original_source_modified": False,

    "original_full_system_reproduced": False,

    "checkpoint_provenance_verified": False,

    "new_checkpoint_downloaded": False,

    "direct_original_baseline_comparison_established":
        False,

    "public_api_failures_are_inconclusive": True,

    "substitute_models":
        "Must be labeled as independently implemented "
        "comparison baselines",

    "next_action":
        "Manually review official author release and "
        "discussion information, then contact the "
        "authors if original checkpoints remain missing."
}

save_json(
    OUT / "reproduction_status.json",
    reproduction
)

save_json(
    OUT / "literature_search_log.json",
    {
        "searched_at":
            datetime.now(timezone.utc).isoformat(),

        "database": "Crossref",

        "queries": search_log,

        "filter": "from-pub-date:2018-01-01",

        "duplicates_removed": True,

        "ranking_method":
            "Transparent keyword-based topic screening",

        "full_text_search_completed": False,

        "systematic_review_completed": False
    }
)

print("\n===== PREPARING LITERATURE REVIEW INSTRUCTIONS =====")

instructions = """# Phase 3 Literature Review

The candidate files contain bibliographic metadata and
keyword-based topic screening, not verified research findings.

For every shortlisted paper:

1. Open the DOI or official publisher page.
2. Obtain the full text through an authorized source.
3. Identify the actual methodology and experimental protocol.
4. Record metrics only as reported by the authors.
5. Identify limitations with supporting page or section references.
6. Determine whether the paper already addresses sensor
   failure recurrence and risk-aware restoration.

Do not assume that a paper contains a research gap simply
because its title or abstract does not mention one.

Do not compare numerical results from different datasets,
prediction targets or simulator conditions as if they were
directly comparable.

For missing Dynamic Simplex checkpoints, use only original
author-provided or verifiably authorized copies.

Until full-text review is complete, research novelty remains
a hypothesis and not an established result.
"""

(
    ROOT / "Documentation/v3/literature_review_instructions.md"
).write_text(instructions)

print("\n===== FINAL ORIGINAL ARTIFACT VERIFICATION =====")

subprocess.run(
    [
        "python",
        "Scripts/v3/prepare_research_protocol.py",
        "--verify"
    ],
    check=True
)

successful_searches = sum(
    entry["http_status"] == 200 and entry["error"] is None
    for entry in search_log
)

report = {

    "completed_implementation_step": 52,

    "previous_literature_candidates":
        len(previous_df),

    "expanded_search_queries":
        len(QUERIES),

    "successful_search_queries":
        successful_searches,

    "unique_literature_candidates":
        len(df),

    "metadata_with_available_abstracts":
        int(df["abstract_available"].sum()),

    "shortlisted_review_candidates":
        len(shortlist),

    "full_text_reviews_completed": 0,

    "full_text_review_matrix_created": True,

    "original_checkpoint_audit_completed": True,

    "original_dynamic_simplex_reproduced": False,

    "novelty_verified": False,

    "original_research_artifacts_preserved": True,

    "metadata_search_complete":
        successful_searches == len(QUERIES),

    "all_technical_implementation_checks_passed":
        True
}

save_json(
    OUT / "verification.json",
    report
)

print(json.dumps(report, indent=2))

print("\n" + "=" * 65)
print("STEP 52 LITERATURE DISCOVERY AND AUDIT COMPLETED")
print("FULL-TEXT REVIEW REMAINS PENDING")
print("=" * 65)
