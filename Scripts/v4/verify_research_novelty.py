import csv
import json
import time
import re
import hashlib

from pathlib import Path
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.parse import urlencode

ROOT = Path.cwd()

OUT = ROOT / "Results/v4/literature"

DOC = ROOT / "Documentation/v4/publication"

def sha(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

def load(path):
    return json.loads(path.read_text())

def verify(inventory):

    for name, digest in inventory.items():

        assert sha(ROOT / name) == digest, name

def crossref(url):

    try:

        request = Request(
            url,
            headers={
                "User-Agent":
                    "Academic-Literature-Review/1.0"
            }
        )

        with urlopen(request, timeout=30) as response:

            return {
                "status": response.status,
                "data": json.load(response)
            }

    except Exception as exc:

        return {
            "status": getattr(exc, "code", None),
            "error": str(exc)
        }

print("===== ORIGINAL RESEARCH VERIFICATION =====")

protected = load(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

verify(protected)

prediction = load(
    ROOT / "Results/v4/statistical_analysis/verification.json"
)

component = load(
    ROOT / "Results/v4/component_comparison/verification.json"
)

reproduction = load(
    ROOT / "Results/v4/reproduction/dependency_audit.json"
)

assert prediction["all_statistical_checks_passed"]
assert component["all_checks_passed"]
assert reproduction["all_audit_checks_passed"]

print("[PASS] Existing research evidence verified")

queries = [
    "autonomous vehicle sensor failure recurrence prediction",
    "intermittent sensor fault recurrence hazard prediction",
    "multi sensor cross sensor temporal failure prognosis",
    "autonomous driving risk aware sensor fault recovery",
    "runtime assurance adaptive controller switching simplex",
    "sensor trust restoration fault tolerant autonomous vehicles",
    "sensor failure prediction survival analysis autonomous systems",
    "safety availability tradeoff sensor fault recovery"
]

records = {}

logs = []

def add_record(item, query):

    doi = item.get("DOI", "").lower()

    if not doi:
        return

    title = " ".join(item.get("title", []))

    year = ""

    for key in [
        "published",
        "published-print",
        "published-online",
        "issued"
    ]:

        date_parts = item.get(
            key, {}
        ).get("date-parts", [])

        if date_parts and date_parts[0]:

            year = date_parts[0][0]
            break

    authors = "; ".join(
        (
            a.get("given", "")
            + " "
            + a.get("family", "")
        ).strip()

        for a in item.get("author", [])
    )

    abstract = re.sub(
        r"<[^>]+>",
        " ",
        item.get("abstract", "") or ""
    )

    if doi in records:

        previous = records[doi]["matched_queries"]

        if query not in previous.split(" | "):

            records[doi]["matched_queries"] += (
                " | " + query
            )

        return

    records[doi] = {
        "doi": doi,
        "title": title,
        "authors": authors,
        "year": year,
        "venue": " ".join(
            item.get("container-title", [])
        ),
        "publisher": item.get("publisher", ""),
        "type": item.get("type", ""),
        "url": "https://doi.org/" + doi,
        "abstract_metadata": abstract,
        "matched_queries": query,
        "screening_status": "pending",
        "full_text_reviewed": False
    }

print("===== VERIFYING ORIGINAL RESEARCH PAPER =====")

anchor = crossref(
    "https://api.crossref.org/works/"
    "10.1145/3576841.3585934"
)

if anchor.get("status") == 200:

    item = anchor["data"]["message"]

    add_record(
        item,
        "Original Dynamic Simplex paper"
    )

    print(
        "[PASS]",
        item.get("title", [])
    )

else:

    print("[PENDING] DOI metadata lookup failed")

print("===== TARGETED LITERATURE DISCOVERY =====")

for query in queries:

    params = urlencode({
        "query.bibliographic": query,
        "rows": 20,
        "filter": "from-pub-date:2010-01-01"
    })

    result = crossref(
        "https://api.crossref.org/works?"
        + params
    )

    items = []

    if result.get("status") == 200:

        items = result[
            "data"
        ]["message"]["items"]

        for item in items:

            add_record(item, query)

    logs.append({
        "query": query,
        "http_status": result.get("status"),
        "returned_records": len(items),
        "error": result.get("error")
    })

    print(
        query,
        "| HTTP:", result.get("status"),
        "| Records:", len(items),
        flush=True
    )

    time.sleep(1)

print("===== WRITING LITERATURE INVENTORY =====")

if records:

    rows = sorted(
        records.values(),
        key=lambda row: (
            -int(row["year"] or 0),
            row["title"]
        )
    )

    with (
        OUT / "literature_candidates.csv"
    ).open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

(OUT / "literature_search_log.json").write_text(
    json.dumps({
        "retrieved_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "source": "Crossref",
        "anchor_doi_status": anchor.get("status"),
        "queries": logs,
        "unique_candidates": len(records),
        "search_scope":
            "Targeted metadata discovery, not systematic review"
    }, indent=4)
)

print("===== RESEARCH CONTRIBUTIONS MATRIX =====")

claims = [
    {
        "contribution":
            "Target-specific cross-sensor recurrence prediction",
        "project_evidence":
            "Frozen V4 target_cross feature configuration",
        "empirical_support": True,
        "global_novelty_verified": False
    },
    {
        "contribution":
            "Statistically supported independent AP improvement",
        "project_evidence":
            "30 parent episodes and 5000 paired cluster bootstrap samples",
        "empirical_support":
            prediction["independent_superiority_supported"],
        "global_novelty_verified": False
    },
    {
        "contribution":
            "Risk-aware restoration using recurrence prediction",
        "project_evidence":
            "Six matched recovery policies and 720 offline replays",
        "empirical_support": True,
        "global_novelty_verified": False
    },
    {
        "contribution":
            "Recovery cost sensitivity evaluation",
        "project_evidence":
            "Seven predefined cost-weight settings",
        "empirical_support": True,
        "global_novelty_verified": False
    }
]

with (
    OUT / "research_contribution_matrix.csv"
).open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(claims[0])
    )

    writer.writeheader()
    writer.writerows(claims)

notes = [
    "# Proposed research contribution",
    "",
    "A Multi-Sensor Failure Prediction and Risk-Aware "
    "Recovery Framework for Autonomous Vehicles",
    "",
    "## Verified experimental evidence",
    "",
    f"- Independent parents: {prediction['independent_parents']}",
    f"- Matched prediction targets: {prediction['matched_prediction_targets']}",
    f"- V4 average precision: {prediction['v4_average_precision']:.6f}",
    f"- Baseline average precision: {prediction['baseline_average_precision']:.6f}",
    f"- AP improvement in percentage points: {prediction['improvement_percentage_points']:.6f}",
    "",
    "## Comparison scope",
    "",
    "- Dynamic Simplex is a related runtime assurance architecture.",
    "- Exact original Dynamic Simplex reproduction remains unverified.",
    "- The component baselines are independently defined abstractions.",
    "- V4 recovery evidence is obtained through offline replay.",
    "",
    "## Novelty qualification",
    "",
    "- Keyword retrieval is not proof of novelty.",
    "- Relevant papers require manual title, abstract and full-text screening.",
    "- No claim of a first-ever method is established.",
    "- Synthetic telemetry faults are not physical sensor-failure validation."
]

(DOC / "novelty_and_research_contributions.md").write_text(
    "\n".join(notes)
)

verify(protected)

report = {
    "completed_implementation_step": 76,
    "literature_queries": len(queries),
    "successful_literature_queries": sum(
        row["http_status"] == 200 for row in logs
    ),
    "unique_literature_candidates": len(records),
    "original_paper_metadata_verified":
        anchor.get("status") == 200,
    "documented_research_contributions": len(claims),
    "independent_prediction_improvement_supported":
        prediction["independent_superiority_supported"],
    "full_text_literature_review_completed": False,
    "global_novelty_verified": False,
    "original_dynamic_simplex_reproduced": False,
    "original_research_preserved": True,
    "technical_audit_completed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("STEP 76 LITERATURE DISCOVERY COMPLETED")
