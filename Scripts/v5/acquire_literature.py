import csv
import json
import hashlib
import re
import time
import shutil
import subprocess

from pathlib import Path
from datetime import datetime, date
from urllib.request import Request, urlopen
from urllib.parse import quote


ROOT = Path.cwd()

SOURCE = ROOT / "Results/v5/literature_screening"

OUT = ROOT / "Results/v5/literature_acquisition"

WINDOWS = Path(
    "/mnt/a/Autonomous_Recovery_Research/Literature_Review"
)

PDF_DIR = WINDOWS / "Full_Text"

PDF_DIR.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

RUN = OUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
RUN.mkdir()

META = RUN / "metadata"
META.mkdir()

MAX_PDF_BYTES = 50 * 1024 * 1024

AS_OF = date.today().isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def get_json(url):
    request = Request(
        url,
        headers={
            "User-Agent": "AcademicLiteratureReview/1.0",
            "Accept": "application/json"
        }
    )

    with urlopen(request, timeout=25) as response:
        return json.loads(response.read())


def publication_date(metadata, key):

    parts = metadata.get(key, {}).get("date-parts", [])

    if not parts or not parts[0]:
        return ""

    return "-".join(
        str(value).zfill(2)
        for value in parts[0]
    )


def valid_pdf(path):

    if not path.exists():
        return False

    if path.stat().st_size < 1024:
        return False

    if path.stat().st_size > MAX_PDF_BYTES:
        return False

    with path.open("rb") as f:
        return f.read(5) == b"%PDF-"


def download_pdf(url, destination):

    if not url.startswith("https://"):
        raise ValueError("Only HTTPS PDF links accepted")

    request = Request(
        url,
        headers={
            "User-Agent": "AcademicLiteratureReview/1.0",
            "Accept": "application/pdf"
        }
    )

    temporary = destination.with_suffix(".part")

    try:

        with urlopen(request, timeout=40) as response:

            content = response.read(MAX_PDF_BYTES + 1)

        if len(content) > MAX_PDF_BYTES:
            raise ValueError("PDF exceeds size limit")

        if not content.startswith(b"%PDF-"):
            raise ValueError("Response is not a PDF")

        temporary.write_bytes(content)

        if not valid_pdf(temporary):
            raise ValueError("Invalid PDF file")

        temporary.replace(destination)

    finally:

        if temporary.exists():
            temporary.unlink()


def inspect_pdf(path, title, doi):

    result = {
        "pdf_sha256": sha(path),
        "pdf_size_bytes": path.stat().st_size,
        "page_count": "",
        "text_extractable": False,
        "identity_check": "manual_review_required"
    }

    if shutil.which("pdfinfo"):

        process = subprocess.run(
            ["pdfinfo", str(path)],
            capture_output=True,
            text=True
        )

        match = re.search(
            r"^Pages:\s+(\d+)",
            process.stdout,
            re.MULTILINE
        )

        if match:
            result["page_count"] = int(match.group(1))

    if not shutil.which("pdftotext"):
        return result

    process = subprocess.run(
        [
            "pdftotext",
            "-f", "1",
            "-l", "3",
            str(path),
            "-"
        ],
        capture_output=True,
        text=True,
        errors="replace"
    )

    extracted = process.stdout.lower()

    result["text_extractable"] = (
        process.returncode == 0
        and len(extracted.strip()) > 200
    )

    if not result["text_extractable"]:
        return result

    if doi.lower() in extracted:

        result["identity_check"] = "doi_detected"

    else:

        title_words = set(
            re.findall(r"[a-z0-9]{3,}", title.lower())
        )

        extracted_words = set(
            re.findall(r"[a-z0-9]{3,}", extracted)
        )

        coverage = len(
            title_words & extracted_words
        ) / max(len(title_words), 1)

        if coverage >= 0.85:
            result["identity_check"] = "title_supported"

    return result


print("=" * 65)
print("FULL-TEXT LITERATURE ACQUISITION")
print("=" * 65)

print("\n===== VERIFYING SCREENING EVIDENCE =====")

priority_path = SOURCE / "priority_papers.csv"

screening = json.loads(
    (SOURCE / "verification.json").read_text()
)

assert screening["completed_implementation_step"] == 94
assert screening["all_implementation_checks_passed"]

protected = {
    path: sha(path)
    for path in SOURCE.rglob("*")
    if path.is_file()
}

with priority_path.open(encoding="utf-8-sig") as f:
    priority = list(csv.DictReader(f))

assert len(priority) == 20

assert len({
    row["doi"].lower().strip()
    for row in priority
}) == 20

assert any(
    row["doi"].lower().strip() == "10.1145/3576841.3585934"
    for row in priority
)

print("[PASS] All 20 priority candidates verified")
print("[PASS] Original Dynamic Simplex paper included")


print("\n===== LOCATING ORIGINAL BASE PAPER =====")

base_destination = PDF_DIR / "LR-063.pdf"

if not base_destination.exists():

    search_locations = [
        WINDOWS,
        Path("/mnt/a/Autonomous_Recovery_Research"),
        Path.home() / "Downloads",
        ROOT
    ]

    for location in search_locations:

        if not location.exists():
            continue

        candidates = location.rglob("3576841.3585934.pdf")

        found = False

        for candidate in candidates:

            if valid_pdf(candidate):

                shutil.copy2(candidate, base_destination)

                print("[PASS] Local base paper copied")
                found = True
                break

        if found:
            break


print("\n===== ACQUIRING PRIORITY PAPERS =====")

records = []

for index, row in enumerate(priority, 1):

    paper_id = row["review_id"]
    doi = row["doi"].lower().strip()
    title = row["title"]

    assert re.fullmatch(r"LR-\d+", paper_id)

    destination = PDF_DIR / (paper_id + ".pdf")

    print("\n{}/20 | {}".format(index, paper_id))
    print(title)

    record = {
        "review_id": paper_id,
        "doi": doi,
        "title": title,
        "screening_year": row.get("year", ""),
        "doi_url": "https://doi.org/" + doi,
        "metadata_verified": False,
        "online_publication_date": "",
        "print_publication_date": "",
        "publication_status": "unverified",
        "retraction_check": "manual_review_required",
        "open_access_status": "unknown",
        "pdf_source": "",
        "pdf_source_url": "",
        "license": "",
        "pdf_status": "manual_acquisition_required",
        "pdf_path": "",
        "pdf_sha256": "",
        "pdf_size_bytes": "",
        "page_count": "",
        "text_extractable": False,
        "identity_check": "not_checked",
        "full_text_review_status": "pending",
        "notes": ""
    }

    notes = []

    try:

        crossref = get_json(
            "https://api.crossref.org/works/"
            + quote(doi, safe="/")
        )["message"]

        write_json(
            META / (paper_id + "_crossref.json"),
            crossref
        )

        record["metadata_verified"] = (
            crossref.get("DOI", "").lower() == doi
        )

        record["online_publication_date"] = publication_date(
            crossref, "published-online"
        )

        record["print_publication_date"] = publication_date(
            crossref, "published-print"
        )

        online = record["online_publication_date"]

        if online and len(online) == 10 and online <= AS_OF:

            record["publication_status"] = (
                "online_publication_date_verified"
            )

        elif str(row.get("year", "")) > AS_OF[:4]:

            record["publication_status"] = (
                "future_issue_requires_manual_verification"
            )

        elif record["metadata_verified"]:

            record["publication_status"] = (
                "doi_record_verified"
            )

        print("[PASS] Crossref metadata retrieved")

    except Exception as exc:

        notes.append("Crossref: " + str(exc))


    links = []

    if not valid_pdf(destination):

        try:

            openalex = get_json(
                "https://api.openalex.org/works/https://doi.org/"
                + quote(doi, safe="/")
            )

            write_json(
                META / (paper_id + "_openalex.json"),
                openalex
            )

            if openalex.get("is_retracted") is True:

                record["retraction_check"] = "retraction_flag_detected"

            elif openalex.get("is_retracted") is False:

                record["retraction_check"] = "no_openalex_retraction_flag"

            oa = openalex.get("open_access") or {}

            record["open_access_status"] = str(
                oa.get("oa_status", "unknown")
            )

            locations = []

            best = openalex.get("best_oa_location")

            if best:
                locations.append(best)

            locations.extend(
                openalex.get("locations") or []
            )

            for location in locations:

                url = location.get("pdf_url")

                if location.get("is_oa") and url:

                    links.append((
                        url,
                        "OpenAlex OA location",
                        location.get("license") or ""
                    ))

        except Exception as exc:

            notes.append("OpenAlex: " + str(exc))


        if not links:

            try:

                semantic = get_json(
                    "https://api.semanticscholar.org/graph/v1/"
                    "paper/DOI:" + quote(doi, safe="/")
                    + "?fields=title,openAccessPdf,isOpenAccess"
                )

                write_json(
                    META / (paper_id + "_semantic_scholar.json"),
                    semantic
                )

                oa_pdf = semantic.get("openAccessPdf") or {}

                if (
                    semantic.get("isOpenAccess")
                    and oa_pdf.get("url")
                ):

                    links.append((
                        oa_pdf["url"],
                        "Semantic Scholar OA link",
                        oa_pdf.get("license") or ""
                    ))

            except Exception as exc:

                notes.append("Semantic Scholar: " + str(exc))


        attempted = set()

        for url, provider, license_name in links:

            if url in attempted:
                continue

            attempted.add(url)

            try:

                download_pdf(url, destination)

                record["pdf_source"] = provider
                record["pdf_source_url"] = url
                record["license"] = license_name

                print("[PASS] Open-access PDF acquired")

                break

            except Exception as exc:

                notes.append(
                    "PDF download: " + str(exc)
                )


    elif valid_pdf(destination):

        record["pdf_source"] = "Existing local PDF"


    if valid_pdf(destination):

        record["pdf_status"] = "pdf_acquired"
        record["pdf_path"] = str(destination)

        record.update(
            inspect_pdf(destination, title, doi)
        )

        print("[PASS] PDF available")
        print("Identity check:", record["identity_check"])
        print("Pages:", record["page_count"])

    else:

        print("[PENDING] Manual full-text acquisition")
        print(record["doi_url"])


    record["notes"] = " | ".join(notes)

    records.append(record)

    write_csv(
        OUT / "full_text_acquisition_register.csv",
        records
    )

    time.sleep(1)


print("\n===== PREPARING ACQUISITION REPORT =====")

acquired = [
    row for row in records
    if row["pdf_status"] == "pdf_acquired"
]

pending = [
    row for row in records
    if row["pdf_status"] != "pdf_acquired"
]

identity_supported = [
    row for row in acquired
    if row["identity_check"] in {
        "doi_detected",
        "title_supported"
    }
]

manual_rows = []

for row in pending:

    manual_rows.append({
        "review_id": row["review_id"],
        "title": row["title"],
        "doi": row["doi"],
        "publisher_link": row["doi_url"],
        "save_filename": row["review_id"] + ".pdf"
    })


write_csv(
    OUT / "full_text_acquisition_register.csv",
    records
)

write_csv(
    RUN / "full_text_acquisition_register.csv",
    records
)

manual_path = OUT / "manual_download_required.csv"

if manual_rows:

    write_csv(manual_path, manual_rows)

else:

    with manual_path.open("w", encoding="utf-8") as f:
        f.write(
            "review_id,title,doi,publisher_link,save_filename\n"
        )


print("\n===== SCREENING INTEGRITY VERIFICATION =====")

for path, expected in protected.items():

    assert sha(path) == expected, path

print("[PASS] Previous screening evidence unchanged")

assert len(records) == 20
assert len(acquired) + len(pending) == 20

verification = {
    "completed_implementation_step": 95,
    "priority_papers": len(records),
    "publication_metadata_verified": sum(
        row["metadata_verified"]
        for row in records
    ),
    "pdfs_acquired": len(acquired),
    "pdf_identity_supported": len(identity_supported),
    "pdfs_requiring_identity_review": (
        len(acquired) - len(identity_supported)
    ),
    "manual_download_required": len(pending),
    "base_paper_pdf_available": valid_pdf(base_destination),
    "acquisition_inventory_completed": True,
    "full_text_acquisition_completed": (
        len(pending) == 0
    ),
    "full_text_literature_review_completed": False,
    "global_novelty_verified": False,
    "paywall_bypassed": False,
    "models_retrained": False,
    "research_results_modified": False,
    "screening_artifacts_unchanged": True,
    "all_implementation_checks_passed": True
}

write_json(
    OUT / "verification.json",
    verification
)

write_json(
    RUN / "verification.json",
    verification
)

for name in [
    "full_text_acquisition_register.csv",
    "manual_download_required.csv",
    "verification.json"
]:

    shutil.copy2(
        OUT / name,
        WINDOWS / name
    )

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 95 ACQUISITION INVENTORY COMPLETED")
print("=" * 65)
