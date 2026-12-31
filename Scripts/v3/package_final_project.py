import copy
import hashlib
import json
import zipfile

from datetime import datetime
from pathlib import Path, PurePosixPath

import pandas as pd

ROOT = Path.cwd()

TITLE = (
    "A Multi-Sensor Failure Prediction and "
    "Risk-Aware Recovery Framework for Autonomous Vehicles"
)

DEST = Path(
    "/mnt/a/Autonomous_Recovery_Research/Final_Deliverables"
)

OLD = (
    DEST /
    "20261224_113012_524113" /
    "Autonomous_Recovery_Research_Expanded_Final.zip"
)

OLD_SHA256 = (
    "15800240e65484df7036696464daad21ee44ba4ac0ad32a67794e0c67e54bce3"
)

DOC = ROOT / "Documentation/v3"

STATS = ROOT / "Results/v3/statistical_analysis"

LIVE = ROOT / "Results/v3/vehicle_trials"


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text()
    )


def transfer(reader, writer):

    digest = hashlib.sha256()

    while True:

        chunk = reader.read(1024 * 1024)

        if not chunk:
            break

        digest.update(chunk)
        writer.write(chunk)

    return digest.hexdigest()


print("===== ORIGINAL ARCHIVE INTEGRITY =====")

assert OLD.is_file()

assert sha256(OLD) == OLD_SHA256

print("[PASS] Original expanded ZIP unchanged")


print("===== VERIFICATION REPORTS =====")

reports = {
    "Results/v3/vehicle_trials/verification.json":
        "all_technical_checks_passed",

    "Results/v3/statistical_analysis/verification.json":
        "all_implementation_checks_passed",

    "Documentation/v3/dashboard_verification.json":
        "all_implementation_checks_passed",

    "Documentation/v3/enhanced_dashboard_verification.json":
        "all_implementation_checks_passed",

    "Documentation/v3/vehicle_control_verification.json":
        "all_implementation_checks_passed",

    "Documentation/v3/publication/publication_verification.json":
        "all_implementation_checks_passed"
}

for file, key in reports.items():

    report = read_json(ROOT / file)

    assert report.get(key) is True, file

    print("[PASS]", file)


print("===== ALL INDEPENDENT TRIALS =====")

trials = pd.read_csv(
    LIVE / "trial_summary.csv"
)

assert len(trials) == 168

assert trials["trial_id"].is_unique

assert trials["scenario_id"].nunique() == 56

assert trials["policy"].nunique() == 3

assert trials["control_steps"].sum() == 100800

assert (trials["control_steps"] == 600).all()

for number, (scenario, group) in enumerate(
    trials.groupby("scenario_id"),
    start=1
):

    assert len(group) == 3

    assert group["policy"].nunique() == 3

    route_hashes = set()
    fault_hashes = set()

    for _, entry in group.iterrows():

        folder = LIVE / entry["trial_id"]

        trace = folder / "live_trace.jsonl"

        assert sha256(trace) == (
            entry["trace_sha256"]
        )

        with trace.open("rb") as file:

            assert sum(
                1 for line in file if line.strip()
            ) == 600

        result = read_json(
            folder / "results.json"
        )

        assert result[
            "recorded_control_steps"
        ] == 600

        assert result["scenario_id"] == scenario

        assert result["policy"] == entry["policy"]

        route_hashes.add(
            result["route_hash"]
        )

        fault_hashes.add(
            result["fault_schedule_sha256"]
        )

    assert len(route_hashes) == 1

    assert len(fault_hashes) == 1

    if number % 10 == 0 or number == 56:

        print(
            f"[PASS] Matched routes: {number}/56",
            flush=True
        )

print("[PASS] All 168 experimental traces")
print("[PASS] 100800 control steps")


print("===== PUBLICATION EVIDENCE INTEGRITY =====")

publication = DOC / "publication"

source_hashes = read_json(
    publication / "source_evidence_hashes.json"
)

for name, digest in source_hashes.items():

    assert sha256(
        STATS / name
    ) == digest, name

figures = read_json(
    publication / "figure_manifest.json"
)

assert len(figures) == 18

for item in figures:

    path = (
        ROOT /
        "Results/v3/publication_figures" /
        item["file"]
    )

    assert sha256(path) == item["sha256"]

assert (
    publication / "conference_manuscript.md"
).read_text().startswith("# " + TITLE)

print("[PASS] All publication source hashes")
print("[PASS] All 18 new figure exports")
print("[PASS] Final manuscript title")


print("===== DASHBOARD SYNTAX VERIFICATION =====")

for path in [
    ROOT / "Dashboard/v3/app.py",
    ROOT / "Dashboard/v3/enhanced_app.py",
    ROOT / "Dashboard/v3/vehicle_control.py",
    ROOT / "Dashboard/v3/fault_lab_worker.py"
]:

    compile(
        path.read_text(),
        str(path),
        "exec"
    )

    print("[PASS]", path.name)

assert "st.html(f" in (
    ROOT / "Dashboard/v3/vehicle_control.py"
).read_text()


print("===== FINAL PROJECT README =====")

readme = f"""# {TITLE}

Vignan's Lara Institute of Technology and Science.

## Contents

- Datasets: Original, fresh and independent research data.
- Models: Trained model checkpoints.
- Scripts: Prediction, recovery and evaluation implementations.
- Configs: Frozen configurations and experimental protocols.
- Results: Experimental evidence and statistical analysis.
- Dashboard: Research and interactive demonstration interfaces.
- Documentation: Manuscript draft and reproducibility records.

## Dashboard

Run from the extracted project directory in Ubuntu WSL,
after preparing the required Python environments:

micromamba run -n dashboard311 python -m streamlit run Dashboard/v3/enhanced_app.py --server.address 127.0.0.1 --server.port 8503 --theme.base dark --theme.primaryColor "#2DD4BF"

Open http://localhost:8503.

The interactive fault lab also requires research311.

The offline dashboard does not require a GPU or live CARLA.
Live simulation and retraining have additional requirements.

## Verified experimental scope

- 168 independent CARLA trials.
- 56 matched route scenarios.
- 100800 recorded control steps.
- 60321 matched prediction targets.
- History-aware, neural and survival prediction models.

## Limitations

V3 improves V1 inference latency and route progress.
It does not establish superiority over the short-history
baseline in independent prediction AP or route progress.

Synthetic telemetry-level failures are used.
Real-world vehicle safety certification is not established.

Exact Dynamic Simplex reproduction remains incomplete.

The conference manuscript is a draft.
Full-text literature review, novelty validation, author and
guide approval, figure visual inspection and conference
formatting are pending.

## External requirements

CARLA binaries, installed Python environments and the
original third-party vendor repository are not bundled.
"""

(DOC / "README_V3_Project.md").write_text(
    readme,
    encoding="utf-8"
)


print("===== FILE INVENTORY =====")

folders = [
    "Scripts/v3",
    "Configs/v3",
    "Models/v3",
    "Datasets/processed/v3",
    "Datasets/raw/v3",
    "Results/v3",
    "Documentation/v3",
    "Dashboard/v3",
    "Tests/v3"
]

new_files = {}

for folder in folders:

    base = ROOT / folder

    if not base.is_dir():
        continue

    count = 0

    for path in sorted(base.rglob("*")):

        if not path.is_file():
            continue

        if path.is_symlink():
            continue

        relative = path.relative_to(ROOT)

        if any(
            part.startswith(".")
            or part == "__pycache__"
            for part in relative.parts
        ):
            continue

        if path.suffix in [
            ".pyc", ".tmp", ".partial"
        ]:
            continue

        new_files[
            relative.as_posix()
        ] = path

        count += 1

    print(folder, ":", count, "files")


print("===== FINAL ZIP CREATION =====")

release = DEST / datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

release.mkdir(
    parents=True,
    exist_ok=False
)

archive = release / (
    "Autonomous_Recovery_Research_V3_Final.zip"
)

temporary = archive.with_suffix(
    ".zip.partial"
)

manifest = {}

MANIFEST_NAME = "V3_SHA256_MANIFEST.json"

with zipfile.ZipFile(OLD, "r") as original:

    names = original.namelist()

    assert len(names) == len(set(names))

    assert not set(names).intersection(new_files)

    assert MANIFEST_NAME not in names

    with zipfile.ZipFile(
        temporary,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=5,
        allowZip64=True
    ) as final:

        for info in original.infolist():

            name = info.filename

            pure = PurePosixPath(name)

            assert not pure.is_absolute()

            assert ".." not in pure.parts

            assert "\\" not in name

            if info.is_dir():

                final.writestr(name, b"")

                continue

            with original.open(info) as reader:

                with final.open(
                    copy.copy(info),
                    "w",
                    force_zip64=True
                ) as writer:

                    manifest[name] = transfer(
                        reader, writer
                    )

        print(
            "[PASS] Original archive entries preserved:",
            len(names),
            flush=True
        )

        for number, (name, path) in enumerate(
            new_files.items(),
            start=1
        ):

            with path.open("rb") as reader:

                with final.open(
                    name,
                    "w",
                    force_zip64=True
                ) as writer:

                    manifest[name] = transfer(
                        reader, writer
                    )

            if number % 100 == 0:

                print(
                    f"Archived new files: "
                    f"{number}/{len(new_files)}",
                    flush=True
                )

        final.writestr(
            MANIFEST_NAME,
            json.dumps(manifest, indent=2)
        )


print("===== FINAL ZIP CHECKSUM VERIFICATION =====")

with zipfile.ZipFile(temporary, "r") as final:

    assert final.testzip() is None

    expected_names = (
        set(manifest) | {MANIFEST_NAME}
    )

    actual_names = {
        info.filename
        for info in final.infolist()
        if not info.is_dir()
    }

    assert expected_names == actual_names

    for name, expected in manifest.items():

        digest = hashlib.sha256()

        with final.open(name) as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):

                digest.update(chunk)

        assert digest.hexdigest() == expected, name

print("[PASS] ZIP CRC integrity")
print("[PASS] All archived file checksums")

assert sha256(OLD) == OLD_SHA256

temporary.rename(archive)

report = {
    "completed_implementation_step": 65,
    "official_project_title": TITLE,
    "archive": str(archive),
    "archive_size_bytes": archive.stat().st_size,
    "archive_size_mb": round(
        archive.stat().st_size / 1000000, 2
    ),
    "archive_sha256": sha256(archive),
    "archived_files": len(manifest),
    "new_v3_files": len(new_files),
    "independent_live_trials": 168,
    "matched_routes": 56,
    "control_steps": 100800,
    "prediction_targets": 60321,
    "publication_figures_total": 20,
    "publication_exports_total": 60,
    "enhanced_dashboard_included": True,
    "interactive_fault_lab_included": True,
    "previous_archives_preserved": True,
    "full_text_literature_review_pending": True,
    "novelty_verified": False,
    "real_world_safety_certified": False,
    "conference_peer_review_completed": False,
    "all_archive_verification_checks_passed": True
}

(release / "package_verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("===== WINDOWS DELIVERABLE LOCATION =====")

print(
    "A:" +
    str(release).removeprefix(
        "/mnt/a"
    ).replace("/", "\\")
)

print("STEP 65 FINAL PACKAGE VERIFIED")
