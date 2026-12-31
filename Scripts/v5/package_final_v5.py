import csv
import json
import copy
import hashlib
import shutil
import zipfile

from pathlib import Path, PurePosixPath
from datetime import datetime

ROOT = Path.cwd()

WINDOWS = Path(
    "/mnt/a/Autonomous_Recovery_Research"
)

OUT = ROOT / "Results/v5/final_package"

INTEGRITY = ROOT / "Results/v5/final_integrity"

OUT.mkdir(parents=True, exist_ok=True)

V4_ARCHIVE = (
    WINDOWS
    / "Final_Deliverables"
    / "20261225_032721_814878"
    / "Autonomous_Recovery_Research_V4_Final.zip"
)

V3_ARCHIVE = (
    WINDOWS
    / "Final_Deliverables"
    / "20261225_013909_079250"
    / "Autonomous_Recovery_Research_V3_Final.zip"
)

EXPECTED_V4_SHA = (
    "8fcd2524a7c5dd3df606407717e4cbf119"
    "fc4534c11790bf8456cdf33e1bf868"
)

EXPECTED_V3_SHA = (
    "276a4b4decb3343089a45ea823db158248f"
    "69800f81f5b96c191529963614fbc"
)

STAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

DESTINATION = (
    WINDOWS
    / "Final_Deliverables"
    / STAMP
)

ARCHIVE_NAME = (
    "Autonomous_Recovery_Research_V5_Final.zip"
)


def sha(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    return json.loads(path.read_text())


def write_json(path, data):

    path.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


def transfer_hash(source, destination):

    digest = hashlib.sha256()

    size = 0

    while True:

        chunk = source.read(1024 * 1024)

        if not chunk:
            break

        destination.write(chunk)

        digest.update(chunk)

        size += len(chunk)

    return {
        "sha256": digest.hexdigest(),
        "size_bytes": size
    }


def member_hash(archive, name):

    digest = hashlib.sha256()

    size = 0

    with archive.open(name) as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

            size += len(chunk)

    return {
        "sha256": digest.hexdigest(),
        "size_bytes": size
    }


def validate_member_name(name):

    path = PurePosixPath(name)

    assert not path.is_absolute(), name

    assert ".." not in path.parts, name

    assert "\\" not in name, name

    assert not (
        path.parts and ":" in path.parts[0]
    ), name


print("=" * 65)
print("AUTONOMOUS RECOVERY V5 FINAL PACKAGING")
print("=" * 65)


print("\n===== VERIFYING STEP 101 APPROVAL =====")

integrity = read_json(
    INTEGRITY / "verification.json"
)

assert integrity["completed_implementation_step"] == 101

assert integrity["all_implementation_checks_passed"]

assert integrity["ready_for_final_research_packaging"]

assert integrity["protected_research_unchanged"]

assert integrity["dashboard_pages_verified"] == 5

assert integrity["v5_artifacts_frozen_for_packaging"] == 1765

print("[PASS] Final project verification completed")


print("\n===== VERIFYING PREVIOUS FINAL ARCHIVES =====")

assert V3_ARCHIVE.is_file(), V3_ARCHIVE

assert V4_ARCHIVE.is_file(), V4_ARCHIVE

assert sha(V3_ARCHIVE) == EXPECTED_V3_SHA

assert sha(V4_ARCHIVE) == EXPECTED_V4_SHA

print("[PASS] V3 final archive preserved")
print("[PASS] V4 final archive preserved")


print("\n===== VERIFYING FROZEN V5 ARTIFACTS =====")

manifest = read_json(
    INTEGRITY / "v5_artifact_manifest.json"
)

assert len(manifest) == (
    integrity["v5_artifacts_frozen_for_packaging"]
)

for index, (relative, item) in enumerate(
    manifest.items(), 1
):

    source = ROOT / relative

    assert source.is_file(), source

    assert not source.is_symlink(), source

    assert source.stat().st_size == item["size_bytes"]

    assert sha(source) == item["sha256"], (
        "Frozen artifact changed: " + relative
    )

    if index % 250 == 0:

        print(
            "Verified:",
            index,
            "/",
            len(manifest),
            flush=True
        )

print("[PASS]", len(manifest), "V5 artifacts verified")


print("\n===== VERIFYING SCIENTIFIC CLAIM BOUNDARIES =====")

assessment = read_json(
    ROOT / "Results/v5/final_limitation_assessment"
    / "verification.json"
)

recovery = read_json(
    ROOT / "Results/v5/final_recovery_assessment"
    / "verification.json"
)

literature = read_json(
    ROOT / "Results/v5/full_text_review"
    / "verification.json"
)

manuscript = read_json(
    ROOT / "Results/v5/manuscript"
    / "verification.json"
)

assert assessment["predictive_improvement_supported"]

assert recovery["recovery_availability_resolved"] is False

assert recovery[
    "v5_live_recovery_superiority_established"
] is False

assert manuscript["global_novelty_verified"] is False

assert manuscript["manuscript_submission_ready"] is False

assert manuscript["real_world_safety_certified"] is False

print("[PASS] Research limitations accurately retained")


print("\n===== PREPARING FINAL DELIVERABLE LOCATION =====")

DESTINATION.mkdir(
    parents=True,
    exist_ok=False
)

temporary_archive = (
    DESTINATION / (ARCHIVE_NAME + ".partial")
)

final_archive = DESTINATION / ARCHIVE_NAME


v5_ap = assessment["v5_average_precision"] * 100

v4_ap = assessment["v4_average_precision"] * 100

gain = assessment["v5_vs_v4_gain_pp"]

lower = assessment["v5_vs_v4_ci_lower"] * 100

upper = assessment["v5_vs_v4_ci_upper"] * 100


readme = f"""# Autonomous Recovery Research V5

## Official project title

A Multi-Sensor Failure Prediction and Risk-Aware Recovery
Framework for Autonomous Vehicles

## Project status

Final verified academic research implementation package.

The archive consolidates the preserved previous V4 deliverable
with 1,765 frozen V5 artifacts and final integrity records.

## Principal research results

- Independent prediction parent episodes: 30
- Derived independent fault episodes: 120
- Matched prediction targets: 270,433
- V5 average precision: {v5_ap:.4f}%
- V4 average precision: {v4_ap:.4f}%
- Primary improvement: {gain:.4f} percentage points
- Paired 95% confidence interval: {lower:.4f} to {upper:.4f} pp
- Bootstrap repetitions: 5,000
- Previous V4 independent live trials: 168
- V5 development-only recovery replays: 2,240
- Feasible new V5 recovery configurations: 0

## Scientific limitations

The predictive improvement is supported by the independent
evaluation.

Recovery availability remains unresolved.

V5 live vehicle superiority is not established.

The original Dynamic Simplex implementation was not fully
reproduced because required checkpoints were unavailable.

Five of twenty prioritized research papers were reviewed in full.
Fifteen priority full-text reviews remain pending.

Global research novelty and real-world vehicle safety
certification are not established.

The conference manuscript is a draft requiring further review,
confirmed authorship, supervisor approval, and venue formatting.

## Important directories

Scripts/v5
Configs/v5
Models/v5
Datasets/raw/v5
Datasets/processed/v5
Results/v5
Dashboard/v5
Documentation/v5

## Dashboard

Extract the complete archive and open its project root.

If the existing dashboard311 environment is available:

    micromamba activate dashboard311

Run:

    python -m streamlit run Dashboard/v5/app.py --server.port 8505 --server.address 127.0.0.1 --theme.base dark --theme.primaryColor "#2dd4bf" --theme.backgroundColor "#0b1320" --theme.secondaryBackgroundColor "#142339" --theme.textColor "#e6edf7"

Open:

    http://localhost:8505

The offline V5 dashboard does not require CARLA or model execution.

Streamlit, pandas, and Altair must be installed in the dashboard
environment. CARLA and other research dependencies are separate
prerequisites for executing live simulation experiments.

Existing earlier dashboards and archived research implementations
are retained.

## Conference manuscript

Documentation/v5/manuscript/Conference_Manuscript_V5.md

Documentation/v5/manuscript/Conference_Manuscript_V5.html

Documentation/v5/manuscript/Submission_Readiness_Checklist.md

The HTML manuscript can be opened offline and printed to PDF.

## Package integrity

V5_PACKAGE_MANIFEST.json lists SHA-256 and file sizes for the
archived research files and package documentation.

The manifest itself is not self-hashed.

The external archive SHA-256 sidecar provides integrity verification
for the complete ZIP, including its manifest.

## External dependencies and literature

Third-party simulator installations, inaccessible original model
checkpoints, and externally acquired full-text literature PDFs
are not newly bundled by the V5 packaging process.

Literature analysis, citations, and reviewed PDF fingerprints
are retained as research evidence.

This package is an academic research deliverable, not an approved
autonomous driving system.
"""


extra_files = [
    INTEGRITY / "verification.json",
    INTEGRITY / "v5_artifact_manifest.json",
    INTEGRITY / "step101_tests.log",
    ROOT / "Scripts/v5/package_final_v5.py"
]

for path in extra_files:

    assert path.is_file(), path


print("\n===== BUILDING CONSOLIDATED V5 ARCHIVE =====")

package_manifest = {}

previous_names = set()

added_names = set()

with zipfile.ZipFile(V4_ARCHIVE, "r") as previous:

    infos = previous.infolist()

    previous_members = [
        item.filename for item in infos
        if not item.is_dir()
    ]

    assert len(set(previous_members)) == len(previous_members)

    assert previous_members

    targets = [
        name
        for name in previous_members
        if (
            name == "Dashboard/v3/app.py"
            or name.endswith("/Dashboard/v3/app.py")
        )
    ]

    assert len(targets) == 1, (
        "Cannot determine project archive layout", targets
    )

    root_prefix = targets[0][
        : -len("Dashboard/v3/app.py")
    ]

    print("Archive project prefix:", repr(root_prefix))

    for name in previous_members:

        validate_member_name(name)

    with zipfile.ZipFile(
        temporary_archive,
        "x",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True
    ) as output:

        copied = 0

        for item in infos:

            name = item.filename

            validate_member_name(name)

            if item.is_dir():

                output.writestr(
                    copy.copy(item), b""
                )

                continue

            assert name not in previous_names

            with previous.open(item, "r") as source:

                with output.open(
                    copy.copy(item),
                    "w",
                    force_zip64=True
                ) as destination:

                    metadata = transfer_hash(
                        source,
                        destination
                    )

            assert metadata["size_bytes"] == item.file_size

            package_manifest[name] = {
                **metadata,
                "source": "preserved_v4_archive"
            }

            previous_names.add(name)

            copied += 1

            if copied % 500 == 0:

                print(
                    "Preserved previous files:",
                    copied,
                    flush=True
                )

        print(
            "[PASS] Previous archived files preserved:",
            len(previous_names)
        )


        print("\n===== ADDING VERIFIED V5 ARTIFACTS =====")

        added = 0

        for relative, item in manifest.items():

            source_path = ROOT / relative

            name = root_prefix + relative

            validate_member_name(name)

            assert name not in previous_names

            assert name not in added_names

            output.write(
                source_path,
                arcname=name
            )

            package_manifest[name] = {
                "sha256": item["sha256"],
                "size_bytes": item["size_bytes"],
                "source": "frozen_v5_artifact"
            }

            added_names.add(name)

            added += 1

            if added % 250 == 0:

                print(
                    "Added:",
                    added,
                    "/",
                    len(manifest),
                    flush=True
                )

        print("[PASS] All frozen V5 artifacts added")


        print("\n===== ADDING FINAL VERIFICATION RECORDS =====")

        for path in extra_files:

            name = (
                root_prefix
                + path.relative_to(ROOT).as_posix()
            )

            assert name not in previous_names

            assert name not in added_names

            output.write(path, arcname=name)

            package_manifest[name] = {
                "sha256": sha(path),
                "size_bytes": path.stat().st_size,
                "source": "final_integrity_evidence"
            }

            added_names.add(name)


        print("\n===== ADDING OPERATING INSTRUCTIONS =====")

        readme_name = root_prefix + "README_V5_FINAL.md"

        assert readme_name not in package_manifest

        readme_bytes = readme.encode("utf-8")

        output.writestr(
            readme_name,
            readme_bytes
        )

        package_manifest[readme_name] = {
            "sha256": hashlib.sha256(
                readme_bytes
            ).hexdigest(),
            "size_bytes": len(readme_bytes),
            "source": "final_operating_instructions"
        }


        print("\n===== WRITING PACKAGE INTEGRITY MANIFEST =====")

        manifest_name = (
            root_prefix + "V5_PACKAGE_MANIFEST.json"
        )

        assert manifest_name not in package_manifest

        output.writestr(
            manifest_name,
            json.dumps(
                package_manifest,
                indent=2,
                sort_keys=True
            )
        )


print("\n===== VERIFYING COMPLETE ZIP CONTENTS =====")

verified_members = 0

with zipfile.ZipFile(
    temporary_archive, "r"
) as archive:

    files = [
        item.filename
        for item in archive.infolist()
        if not item.is_dir()
    ]

    assert len(files) == len(set(files))

    assert set(files) == (
        set(package_manifest)
        | {manifest_name}
    )

    internal_manifest = json.loads(
        archive.read(manifest_name)
    )

    assert internal_manifest == package_manifest

    for index, (name, expected) in enumerate(
        package_manifest.items(), 1
    ):

        actual = member_hash(
            archive,
            name
        )

        assert actual["sha256"] == expected["sha256"], name

        assert actual["size_bytes"] == (
            expected["size_bytes"]
        ), name

        verified_members += 1

        if index % 500 == 0:

            print(
                "Verified ZIP files:",
                index,
                "/",
                len(package_manifest),
                flush=True
            )

    required_members = [
        "Dashboard/v5/app.py",
        "Dashboard/v5/test_dashboard.py",
        "Results/v5/dashboard/source_manifest.json",
        "Results/v5/final_integrity/verification.json",
        "Documentation/v5/manuscript/Conference_Manuscript_V5.md",
        "Documentation/v5/manuscript/Conference_Manuscript_V5.html",
        "README_V5_FINAL.md",
        "V5_PACKAGE_MANIFEST.json"
    ]

    for relative in required_members:

        assert root_prefix + relative in files

    assert verified_members == len(package_manifest)

    assert archive.testzip() is None

print("[PASS] All archived research files verified")
print("[PASS] ZIP CRC integrity verified")
print("[PASS] Required final deliverables present")


print("\n===== FINAL ORIGINAL ARTIFACT INTEGRITY CHECK =====")

assert sha(V3_ARCHIVE) == EXPECTED_V3_SHA

assert sha(V4_ARCHIVE) == EXPECTED_V4_SHA

for relative, item in manifest.items():

    assert sha(
        ROOT / relative
    ) == item["sha256"], relative

print("[PASS] Previous final archives unchanged")
print("[PASS] All frozen V5 artifacts unchanged")


print("\n===== FINALIZING VERIFIED ARCHIVE =====")

assert not final_archive.exists()

temporary_archive.replace(final_archive)

archive_sha = sha(final_archive)

archive_size = final_archive.stat().st_size

checksum_path = (
    DESTINATION / (ARCHIVE_NAME + ".sha256")
)

checksum_path.write_text(
    archive_sha + "  " + ARCHIVE_NAME + "\n",
    encoding="utf-8"
)

write_json(
    DESTINATION / "V5_PACKAGE_MANIFEST.json",
    package_manifest
)


verification = {
    "completed_implementation_step": 102,
    "official_title": manuscript["official_title"],
    "archive": str(final_archive),
    "archive_size_mb": round(
        archive_size / (1024 * 1024), 2
    ),
    "archive_sha256": archive_sha,
    "preserved_previous_archived_files": len(previous_names),
    "frozen_v5_artifacts_included": len(manifest),
    "verified_archived_files": verified_members,
    "archived_files_including_final_manifest": (
        verified_members + 1
    ),
    "previous_final_archives_preserved": True,
    "frozen_v5_artifacts_unchanged": True,
    "independent_prediction_targets": (
        assessment["independent_prediction_targets"]
    ),
    "predictive_improvement_supported": True,
    "v5_average_precision": (
        assessment["v5_average_precision"]
    ),
    "v5_vs_v4_gain_pp": gain,
    "enhanced_v5_dashboard_included": True,
    "conference_manuscript_draft_included": True,
    "literature_reviewed_papers": (
        literature["full_text_papers_reviewed"]
    ),
    "remaining_priority_full_text_reviews": (
        literature["remaining_full_text_reviews"]
    ),
    "external_literature_pdfs_newly_bundled": False,
    "recovery_availability_resolved": False,
    "v5_live_recovery_superiority_established": False,
    "original_dynamic_simplex_reproduced": False,
    "global_novelty_verified": False,
    "real_world_safety_certified": False,
    "manuscript_submission_ready": False,
    "all_archive_verification_checks_passed": True,
    "planned_implementation_completed": True
}

write_json(
    DESTINATION / "FINAL_V5_VERIFICATION.json",
    verification
)

write_json(
    OUT / "verification.json",
    verification
)

(
    DESTINATION / "README_V5_FINAL.md"
).write_text(
    readme,
    encoding="utf-8"
)

print(json.dumps(verification, indent=4))

windows_destination = (
    "A:\\Autonomous_Recovery_Research\\"
    "Final_Deliverables\\"
    + STAMP
)

print("\n===== WINDOWS DELIVERABLE LOCATION =====")

print(windows_destination)

print("=" * 65)
print("STEP 102 FINAL V5 PROJECT PACKAGE VERIFIED")
print("=" * 65)
