import copy
import hashlib
import json
import shutil
import zipfile

from datetime import datetime
from pathlib import Path, PurePosixPath

ROOT = Path.cwd()

DEST = Path(
    "/mnt/a/Autonomous_Recovery_Research/Final_Deliverables"
)

TITLE = (
    "A Multi-Sensor Failure Prediction and Risk-Aware "
    "Recovery Framework for Autonomous Vehicles"
)

ARCHIVES = {
    "20261223_234632/Autonomous_Recovery_Research_Final.zip":
        "3463d9f3002cc4adaf0d7767b674f846dfb514d9cbb7e1fda957087799cd7e1c",

    "20261224_113012_524113/Autonomous_Recovery_Research_Expanded_Final.zip":
        "15800240e65484df7036696464daad21ee44ba4ac0ad32a67794e0c67e54bce3",

    "20261225_013909_079250/Autonomous_Recovery_Research_V3_Final.zip":
        "276a4b4decb3343089a45ea823db158248f69800f81f5b96c191529963614fbc"
}

def stream_hash(stream):
    digest = hashlib.sha256()

    while True:
        chunk = stream.read(1024 * 1024)

        if not chunk:
            break

        digest.update(chunk)

    return digest.hexdigest()


def sha256(path):
    with path.open("rb") as stream:
        return stream_hash(stream)


def load_json(path):
    return json.loads(path.read_text())


def verify_archive_protection():
    for relative, expected in ARCHIVES.items():
        path = DEST / relative

        assert path.is_file(), path
        assert sha256(path) == expected, path

        print("[PASS]", path.name, "unchanged")


def verify_hashes(records, base=ROOT):
    for relative, expected in records.items():
        path = base / relative

        assert path.is_file(), path
        assert sha256(path) == expected, path

    return len(records)


print("=" * 65)
print("FINAL V4 RESEARCH PACKAGE")
print("=" * 65)

print("\n===== ORIGINAL ARCHIVE PROTECTION =====")

verify_archive_protection()

print("\n===== PROTECTED RESEARCH VERIFICATION =====")

protected = load_json(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

protected_count = verify_hashes(protected)

assert protected_count == 2051

print("[PASS]", protected_count, "protected files unchanged")

frozen = load_json(
    ROOT /
    "Results/v4/independent_protocol/frozen_artifacts.json"
)

frozen_count = verify_hashes(frozen)

assert frozen_count == 54

print("[PASS]", frozen_count, "frozen experimental artifacts")


print("\n===== INDEPENDENT RESEARCH EVIDENCE =====")

evaluation = ROOT / "Results/v4/independent_evaluation"
statistics = ROOT / "Results/v4/statistical_analysis"
components = ROOT / "Results/v4/component_comparison"
publication = ROOT / "Documentation/v4/publication"

stats = load_json(
    statistics / "verification.json"
)

component_results = load_json(
    components / "verification.json"
)

publication_results = load_json(
    publication / "publication_verification.json"
)

assert stats["independent_parents"] == 30
assert stats["derived_fault_episodes"] == 120
assert stats["matched_prediction_targets"] == 272728
assert stats["bootstrap_replicates"] == 5000
assert stats["independent_superiority_supported"] is True
assert stats["difference_ci_lower"] > 0

assert component_results["total_matched_replays"] == 720
assert component_results["total_compared_policies"] == 6

assert publication_results["completed_implementation_step"] == 77
assert publication_results["all_implementation_checks_passed"]

print("[PASS] Independent prediction superiority evidence")
print("[PASS] 720 matched offline recovery replays")
print("[PASS] Publication manuscript and evidence")

freeze = load_json(
    evaluation / "evaluation_freeze.json"
)

verify_hashes(freeze["model_artifacts"])
verify_hashes(freeze["input_hashes"])

verify_hashes(
    load_json(statistics / "source_hashes.json"),
    evaluation
)

verify_hashes(
    load_json(publication / "source_evidence_hashes.json")
)

print("[PASS] Frozen evaluation inputs and evidence unchanged")


print("\n===== PUBLICATION FIGURE VERIFICATION =====")

figures = load_json(
    publication / "figure_manifest.json"
)

figure_dir = ROOT / "Results/v4/publication_figures"

assert len(figures) == 18

for item in figures:
    path = figure_dir / Path(item["file"]).name

    assert path.is_file(), path
    assert sha256(path) == item["sha256"], path
    assert path.stat().st_size == item["size_bytes"]

print("[PASS] All 18 new publication figure exports")


print("\n===== PREPARING FINAL PROJECT DOCUMENTATION =====")

readme = ROOT / "Documentation/v4/FINAL_V4_PACKAGE_README.md"

readme.write_text(f"""# {TITLE}

## Academic research project

V4 final research implementation.

## Primary independent prediction results

- Independent parent driving episodes: 30
- Derived synthetic fault episodes: 120
- Matched prediction targets: 272728
- V4 average precision: {stats['v4_average_precision']:.6f}
- Short-history average precision: {stats['baseline_average_precision']:.6f}
- Paired bootstrap replicates: 5000
- AP difference confidence interval:
  {stats['difference_ci_lower']:.6f} to
  {stats['difference_ci_upper']:.6f}

## Recovery evaluation

- Six compared recovery policies
- 720 matched offline policy replays
- Seven recovery cost-weight settings
- Cost reduction against fixed-dwell recovery:
  {component_results['v4_cost_reduction_vs_dwell_percent']:.2f}%

## Previous live vehicle experiments

V3 contains 168 CARLA closed-loop trials across
56 matched routes and 100800 control steps.

V4 recovery evaluation is offline.
V4 closed-loop vehicle superiority has not been established.

## Important project directories

- Scripts/v4: V4 research implementation
- Models/v4: trained recurrence predictors and calibration
- Configs/v4: frozen experimental configurations
- Datasets/raw/v4: independent CARLA telemetry
- Datasets/processed/v4: fault schedules and processed data
- Results/v4: prediction, recovery and statistical results
- Documentation/v4/publication: manuscript and research evidence
- Dashboard: previous verified dashboard implementations

## Dashboard

The enhanced V3 dashboard and interactive fault laboratory
are retained. They are not presented as a V4 live dashboard.

The dashboard requires compatible Python dependencies,
the project evidence files and a running Streamlit server.

## Limitations

- Faults are synthetic telemetry-level sensor faults.
- Real-world vehicle safety certification is not established.
- Full original Dynamic Simplex reproduction remains incomplete.
- V4 does not outperform every comparator in every fault family.
- Offline recovery costs depend on the specified cost weights.
- Full-text literature review and novelty verification remain pending.
- Manuscript author approval and conference formatting are pending.
- Publication acceptance is not guaranteed.
""")

print("[PASS] Final V4 project README created")


print("\n===== COLLECTING V4 PROJECT FILES =====")

directories = [
    "Scripts/v4",
    "Models/v4",
    "Configs/v4",
    "Datasets/raw/v4",
    "Datasets/processed/v4",
    "Results/v4",
    "Documentation/v4",
    "Dashboard/v4",
    "Tests/v4"
]

v4_files = {}

for relative in directories:
    directory = ROOT / relative

    if not directory.exists():
        continue

    count = 0

    for path in sorted(directory.rglob("*")):

        if not path.is_file():
            continue

        assert not path.is_symlink(), path

        if "__pycache__" in path.parts:
            continue

        if any(part.startswith(".") for part in
               path.relative_to(ROOT).parts):
            continue

        if path.suffix in {".pyc", ".pyo", ".lock", ".tmp"}:
            continue

        if path.name == "step78_final_packaging.txt":
            continue

        name = path.relative_to(ROOT).as_posix()

        assert name not in v4_files

        v4_files[name] = path
        count += 1

    print(relative, ":", count, "files")

assert v4_files

v4_hashes = {
    name: sha256(path)
    for name, path in v4_files.items()
}

print("New V4 files:", len(v4_files))


print("\n===== PREPARING FINAL ARCHIVE =====")

old_archive = DEST / list(ARCHIVES)[-1]

run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

output = DEST / run_id
output.mkdir(parents=True, exist_ok=False)

archive = output / "Autonomous_Recovery_Research_V4_Final.zip"

temporary = output / "Autonomous_Recovery_Research_V4_Final.zip.partial"

expected_hashes = {}


def validate_name(name):
    p = PurePosixPath(name)

    assert not p.is_absolute(), name
    assert ".." not in p.parts, name
    assert "\\" not in name, name
    assert ":" not in name, name


with zipfile.ZipFile(old_archive, "r") as source:

    names = source.namelist()

    assert len(names) == len(set(names))

    suffix = "Models/proposed/history_aware_recurrence.joblib"

    matches = [
        name for name in names
        if name.endswith(suffix)
    ]

    assert len(matches) == 1, matches

    prefix = matches[0][:-len(suffix)]

    print("Previous ZIP entries:", len(names))

    for name in names:
        validate_name(name)

    new_names = {
        prefix + name for name in v4_files
    }

    assert not new_names.intersection(names)

    manifest_name = prefix + "V4_ARCHIVE_MANIFEST.json"

    assert manifest_name not in names
    assert manifest_name not in new_names

    with zipfile.ZipFile(
        temporary,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True
    ) as target:

        print("\n===== PRESERVING PREVIOUS ARCHIVE CONTENTS =====")

        for entry in source.infolist():

            if entry.is_dir():
                target.writestr(copy.copy(entry), b"")
                continue

            digest = hashlib.sha256()

            with source.open(entry) as src:
                with target.open(
                    copy.copy(entry), "w", force_zip64=True
                ) as dst:

                    while True:
                        chunk = src.read(1024 * 1024)

                        if not chunk:
                            break

                        digest.update(chunk)
                        dst.write(chunk)

            expected_hashes[entry.filename] = (
                digest.hexdigest()
            )

        original_files = len(expected_hashes)

        print("[PASS]", original_files, "previous files preserved")

        print("\n===== ADDING V4 FILES =====")

        for index, (name, path) in enumerate(
            v4_files.items(), 1
        ):
            archive_name = prefix + name

            validate_name(archive_name)

            target.write(path, archive_name)

            expected_hashes[archive_name] = v4_hashes[name]

            if index % 100 == 0:
                print(
                    "Archived:",
                    index,
                    "/",
                    len(v4_files)
                )

        manifest = json.dumps(
            {
                "official_title": TITLE,
                "implementation_step": 78,
                "original_files": original_files,
                "new_v4_files": len(v4_files),
                "file_sha256": expected_hashes
            },
            indent=2
        ).encode("utf-8")

        target.writestr(manifest_name, manifest)

        expected_hashes[manifest_name] = (
            hashlib.sha256(manifest).hexdigest()
        )


print("\n===== FINAL ZIP INTEGRITY VERIFICATION =====")

with zipfile.ZipFile(temporary, "r") as final:

    assert final.testzip() is None

    print("[PASS] ZIP CRC verification")

    actual_names = [
        item.filename
        for item in final.infolist()
        if not item.is_dir()
    ]

    assert len(actual_names) == len(set(actual_names))

    assert set(actual_names) == set(expected_hashes)

    for index, (name, expected) in enumerate(
        expected_hashes.items(), 1
    ):
        with final.open(name) as stream:
            assert stream_hash(stream) == expected, name

        if index % 250 == 0:
            print(
                "Verified:",
                index,
                "/",
                len(expected_hashes)
            )

print("[PASS] Every archived file checksum verified")


print("\n===== FINAL SOURCE INTEGRITY CHECK =====")

verify_archive_protection()

assert verify_hashes(protected) == 2051
assert verify_hashes(frozen) == 54
assert verify_hashes(v4_hashes) == len(v4_files)

print("[PASS] Original and new research artifacts unchanged")

temporary.rename(archive)

archive_hash = sha256(archive)

verification = {
    "completed_implementation_step": 78,
    "official_title": TITLE,
    "archive": str(archive),
    "archive_size_mb": round(
        archive.stat().st_size / 1_000_000, 2
    ),
    "archive_sha256": archive_hash,
    "archived_files_including_manifest": len(expected_hashes),
    "previous_archived_files": original_files,
    "new_v4_files": len(v4_files),
    "protected_artifacts_verified": protected_count,
    "previous_archives_preserved": True,
    "v4_independent_parents": 30,
    "v4_derived_fault_episodes": 120,
    "v4_matched_prediction_targets": 272728,
    "prediction_bootstrap_replicates": 5000,
    "prediction_superiority_over_short_history_supported": True,
    "matched_offline_recovery_replays": 720,
    "recovery_policies_compared": 6,
    "v3_live_closed_loop_trials": 168,
    "publication_figures_total": 26,
    "publication_exports_total": 78,
    "enhanced_v3_dashboard_preserved": True,
    "v4_live_vehicle_superiority_verified": False,
    "original_dynamic_simplex_reproduced": False,
    "full_text_literature_review_pending": True,
    "novelty_verified": False,
    "real_world_safety_certified": False,
    "conference_peer_review_completed": False,
    "all_archive_verification_checks_passed": True
}

(output / "V4_FINAL_VERIFICATION.json").write_text(
    json.dumps(verification, indent=4)
)

(output / "SHA256SUMS.txt").write_text(
    f"{archive_hash}  {archive.name}\n"
)

print(json.dumps(verification, indent=4))

print("\n===== WINDOWS DELIVERABLE LOCATION =====")

print(
    "A:\\Autonomous_Recovery_Research\\Final_Deliverables\\"
    + run_id
)

print("=" * 65)
print("STEP 78 COMPLETED SUCCESSFULLY")
print("FINAL V4 RESEARCH PACKAGE VERIFIED")
print("=" * 65)

