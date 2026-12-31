import csv
import json
import hashlib
import time

from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote

ROOT = Path.cwd()

SOURCE = (
    ROOT /
    "Results/v5/full_text_review/priority_review_status.csv"
)

OUT = ROOT / "Results/v5_extension/literature_review"

PDFS = Path(
    "/mnt/a/Autonomous_Recovery_Research/"
    "Literature_Review_Extension/PDFs"
)

OUT.mkdir(parents=True, exist_ok=True)
PDFS.mkdir(parents=True, exist_ok=True)

original_hash = hashlib.sha256(
    SOURCE.read_bytes()
).hexdigest()

with SOURCE.open() as file:

    rows = list(csv.DictReader(file))

pending = [
    row for row in rows
    if row["status"] == "full_text_review_pending"
]

assert len(rows) == 20
assert len(pending) == 15

print("=" * 65)
print("STEP 119: REMAINING FULL-TEXT ACQUISITION")
print("=" * 65)

HEADERS = {
    "User-Agent": "Academic-Literature-Review/1.0",
    "Accept": "application/json"
}


def get_json(url):

    try:

        request = Request(
            url,
            headers=HEADERS
        )

        with urlopen(
            request,
            timeout=15
        ) as response:

            return json.load(response)

    except Exception:

        return {}


def valid_pdf(path):

    if not path.is_file():

        return False

    with path.open("rb") as file:

        header = file.read(1024)

    return (
        b"%PDF-" in header
        and path.stat().st_size > 10000
    )


def download_pdf(url, target):

    if not url.startswith("https://"):

        return False

    temporary = target.with_suffix(".download")

    try:

        request = Request(
            url,
            headers={
                "User-Agent": "Academic-Literature-Review/1.0",
                "Accept": "application/pdf"
            }
        )

        with urlopen(
            request,
            timeout=30
        ) as response:

            data = response.read(
                50 * 1024 * 1024 + 1
            )

        if len(data) > 50 * 1024 * 1024:

            return False

        if b"%PDF-" not in data[:1024]:

            return False

        if len(data) <= 10000:

            return False

        temporary.write_bytes(data)

        if not valid_pdf(temporary):

            return False

        temporary.replace(target)

        return True

    except Exception:

        return False

    finally:

        if temporary.exists():

            temporary.unlink()


inventory = []

for index, row in enumerate(pending, 1):

    review_id = row["review_id"]

    doi = row["doi"]

    title = row["title"]

    target = PDFS / (review_id + ".pdf")

    print(
        "\n===== PAPER {}/15: {} =====".format(
            index,
            review_id
        )
    )

    print(title)
    print("DOI:", doi)

    candidates = []

    metadata = get_json(
        "https://api.crossref.org/works/"
        + quote(doi, safe="/")
    ).get("message", {})

    for item in metadata.get("link", []):

        if item.get(
            "content-type", ""
        ) == "application/pdf":

            candidates.append((
                "Crossref publisher link",
                item.get("URL", "")
            ))

    openalex = get_json(
        "https://api.openalex.org/works/"
        "https://doi.org/"
        + quote(doi, safe="/")
    )

    locations = openalex.get("locations") or []

    best = openalex.get("best_oa_location")

    if best:

        locations = [best] + locations

    for location in locations:

        if location.get("is_oa"):

            url = location.get("pdf_url")

            if url:

                candidates.append((
                    "OpenAlex open-access location",
                    url
                ))

    semantic = get_json(
        "https://api.semanticscholar.org/graph/v1/paper/DOI:"
        + quote(doi, safe="/")
        + "?fields=title,openAccessPdf"
    )

    oa = semantic.get("openAccessPdf") or {}

    if oa.get("url"):

        candidates.append((
            "Semantic Scholar public full text",
            oa["url"]
        ))

    if doi.startswith("10.3390/"):

        candidates.append((
            "Official MDPI article",
            "https://doi.org/" + doi
        ))

    seen = set()

    unique_candidates = []

    for source_name, url in candidates:

        if url and url not in seen:

            unique_candidates.append(
                (source_name, url)
            )

            seen.add(url)

    acquired = valid_pdf(target)

    acquisition_source = ""

    acquired_url = ""

    if acquired:

        acquisition_source = "Existing local PDF"

        print("[PASS] Existing PDF preserved")

    elif target.exists():

        print("[WARNING] Existing file needs manual inspection")

    else:

        for source_name, url in unique_candidates:

            print("Trying:", source_name)

            if download_pdf(url, target):

                acquired = True

                acquisition_source = source_name

                acquired_url = url

                print("[PASS] PDF acquired")

                break

    if not acquired:

        print("[PENDING] Manual full-text acquisition required")

        print("Publisher:", "https://doi.org/" + doi)

    inventory.append({
        "review_id": review_id,
        "doi": doi,
        "title": title,
        "publisher_url": "https://doi.org/" + doi,
        "crossref_metadata_retrieved": bool(metadata),
        "open_access_candidates": len(unique_candidates),
        "pdf_acquired": acquired,
        "pdf_identity_verified": False,
        "full_text_review_completed": False,
        "acquisition_source": acquisition_source,
        "acquired_url": acquired_url,
        "pdf_path": str(target) if acquired else "",
        "pdf_sha256": (
            hashlib.sha256(
                target.read_bytes()
            ).hexdigest()
            if acquired else ""
        )
    })

    time.sleep(1)

inventory_path = OUT / "remaining_literature_inventory.csv"

with inventory_path.open(
    "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(inventory[0])
    )

    writer.writeheader()
    writer.writerows(inventory)

manual = [
    row for row in inventory
    if not row["pdf_acquired"]
]

with (OUT / "manual_download_required.csv").open(
    "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(inventory[0])
    )

    writer.writeheader()
    writer.writerows(manual)

acquired_count = sum(
    row["pdf_acquired"]
    for row in inventory
)

assert hashlib.sha256(
    SOURCE.read_bytes()
).hexdigest() == original_hash

verification = {
    "implementation_step": 119,
    "previously_reviewed_papers": 5,
    "remaining_priority_papers": 15,
    "additional_pdfs_acquired": acquired_count,
    "manual_download_required": len(manual),
    "new_pdf_identities_verified": 0,
    "new_full_text_reviews_completed": 0,
    "full_text_acquisition_completed": (
        acquired_count == 15
    ),
    "full_text_literature_review_completed": False,
    "global_novelty_verified": False,
    "previous_review_evidence_unchanged": True,
    "models_retrained": False,
    "research_results_modified": False,
    "acquisition_inventory_completed": True
}

(OUT / "acquisition_verification.json").write_text(
    json.dumps(
        verification,
        indent=4
    )
)

print("\n===== MANUAL DOWNLOAD REQUIREMENTS =====")

for row in manual:

    print(
        row["review_id"],
        "|",
        row["publisher_url"]
    )

print("\n===== ACQUISITION VERIFICATION =====")

print(json.dumps(
    verification,
    indent=4
))

print("\nPDF DIRECTORY:", PDFS)

print("=" * 65)
print("STEP 119 ACQUISITION INVENTORY COMPLETED")
print("=" * 65)
