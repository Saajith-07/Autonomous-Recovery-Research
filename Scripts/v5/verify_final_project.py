import json
import hashlib
import subprocess

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path.cwd()

OUT = ROOT / "Results/v5/final_integrity"

WINDOWS = Path(
    "/mnt/a/Autonomous_Recovery_Research"
)

OUT.mkdir(parents=True, exist_ok=True)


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


def verify_hash_map(path):

    assert path.is_file(), path

    records = read_json(path)

    assert isinstance(records, dict)
    assert records

    for relative, expected in records.items():

        source = ROOT / relative

        assert source.is_file(), (
            "Missing protected artifact: " + str(source)
        )

        assert isinstance(expected, str)
        assert len(expected) == 64

        assert sha(source) == expected, (
            "Protected artifact changed: " + relative
        )

    return len(records)


print("=" * 65)
print("FINAL V5 PROJECT VERIFICATION")
print("=" * 65)


print("\n===== VERIFYING PREVIOUS RESEARCH ARTIFACTS =====")

manifest_paths = {
    "previous_research": (
        ROOT / "Results/v4/protocol"
        / "protected_artifacts.json"
    ),
    "frozen_v4": (
        ROOT / "Results/v4/independent_protocol"
        / "frozen_artifacts.json"
    ),
    "frozen_v5": (
        ROOT / "Results/v5/independent_prediction_protocol"
        / "frozen_artifacts.json"
    )
}

protected_counts = {}

for name, path in manifest_paths.items():

    count = verify_hash_map(path)

    protected_counts[name] = count

    print("[PASS]", name, ":", count, "artifacts")


assert protected_counts["previous_research"] == 2051

assert protected_counts["frozen_v4"] == 54

assert protected_counts["frozen_v5"] == 138


print("\n===== VERIFYING PREVIOUS FINAL ARCHIVES =====")

archives = {
    (
        WINDOWS / "Final_Deliverables"
        / "20261225_013909_079250"
        / "Autonomous_Recovery_Research_V3_Final.zip"
    ): (
        "276a4b4decb3343089a45ea823db158248f"
        "69800f81f5b96c191529963614fbc"
    ),
    (
        WINDOWS / "Final_Deliverables"
        / "20261225_032721_814878"
        / "Autonomous_Recovery_Research_V4_Final.zip"
    ): (
        "8fcd2524a7c5dd3df606407717e4cbf119"
        "fc4534c11790bf8456cdf33e1bf868"
    )
}

for path, expected in archives.items():

    assert path.is_file(), path

    assert sha(path) == expected, (
        "Previous archive checksum mismatch: " + str(path)
    )

    print("[PASS]", path.name)


print("\n===== VERIFYING ORIGINAL BASELINE REPOSITORY =====")

baseline = ROOT / "Baselines/Dynamic_Simplex"

assert baseline.is_dir(), baseline

commit = subprocess.check_output(
    [
        "git",
        "--no-optional-locks",
        "-C", str(baseline),
        "rev-parse", "HEAD"
    ],
    text=True
).strip()

assert commit == (
    "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
)

tracked_changes = subprocess.check_output(
    [
        "git",
        "--no-optional-locks",
        "-C", str(baseline),
        "status",
        "--porcelain",
        "--untracked-files=no"
    ],
    text=True
).strip()

assert not tracked_changes, (
    "Original repository contains tracked changes:\n"
    + tracked_changes
)

print("[PASS] Original repository commit verified")
print("[PASS] No tracked repository modifications")


print("\n===== VERIFYING RECENT RESEARCH EVIDENCE =====")

recent_manifests = [
    ROOT / "Results/v5/full_text_review"
    / "review_source_hashes.json",

    ROOT / "Results/v5/novelty_assessment"
    / "source_hashes.json",

    ROOT / "Results/v5/final_recovery_assessment"
    / "source_hashes.json",

    ROOT / "Results/v5/manuscript"
    / "source_hashes.json",

    ROOT / "Results/v5/dashboard"
    / "previous_dashboard_hashes.json"
]

recent_counts = {}

for path in recent_manifests:

    count = verify_hash_map(path)

    recent_counts[
        str(path.relative_to(ROOT))
    ] = count

    print(
        "[PASS]",
        path.relative_to(ROOT),
        "|", count, "references"
    )


print("\n===== VERIFYING FINAL CONFERENCE MANUSCRIPT =====")

MANUSCRIPT = ROOT / "Documentation/v5/manuscript"

EXPORTED = WINDOWS / "Conference_Manuscript/V5"

expected_manuscript_hashes = {
    "Conference_Manuscript_V5.md": (
        "37f7f6e6fd4c2360a1b1c6ddf56c322e"
        "14d9f57de07d40433b99a1ebea3e47b5"
    ),
    "Conference_Manuscript_V5.html": (
        "4822b9ac32e8832e27bcbf748efb0b999"
        "67fc0ce3905d1c6db78735b5685e875"
    ),
    "Submission_Readiness_Checklist.md": (
        "0b7bb7f9dea0107f68b4e70e653ddc934"
        "381c7303ecf28637e669f7f063c581c"
    )
}

for filename, expected in expected_manuscript_hashes.items():

    original = MANUSCRIPT / filename

    exported = EXPORTED / filename

    assert original.is_file(), original
    assert exported.is_file(), exported

    assert sha(original) == expected, original

    assert sha(exported) == expected, exported

    print("[PASS]", filename)


print("\n===== VERIFYING DASHBOARD SOURCE INTEGRITY =====")

dashboard_result = read_json(
    ROOT / "Results/v5/dashboard/verification.json"
)

assert dashboard_result["all_implementation_checks_passed"]

APP = ROOT / "Dashboard/v5/app.py"

assert sha(APP) == dashboard_result["dashboard_sha256"]

dashboard_manifest = read_json(
    ROOT / "Results/v5/dashboard/source_manifest.json"
)

for name, item in dashboard_manifest.items():

    path = ROOT / item["path"]

    assert path.is_file(), path

    assert sha(path) == item["sha256"], name

    print("[PASS] Dashboard source:", name)


print("\n===== FINAL DASHBOARD FUNCTIONAL TESTS =====")

pages = [
    "Research overview",
    "Prediction analytics",
    "Recovery analytics",
    "Literature and novelty",
    "Research evidence"
]

app = AppTest.from_file(
    str(APP),
    default_timeout=60
)

app.run()

assert len(app.exception) == 0, str(app.exception)

assert len(app.error) == 0

verified_pages = []

for page in pages:

    app.sidebar.radio[0].set_value(page).run()

    assert len(app.exception) == 0, (
        page, str(app.exception)
    )

    # Recovery analytics deliberately displays an
    # evidence-based warning about inferior route progress.
    assert not any(
        "Research evidence verification failed"
        in element.value
        for element in app.error
    )

    verified_pages.append(page)

    print("[PASS]", page)


print("\n===== VERIFYING FAULT-FAMILY FILTERS =====")

app.sidebar.radio[0].set_value(
    "Prediction analytics"
).run()

options = list(app.selectbox[0].options)

assert len(options) == 5

for option in options:

    app.selectbox[0].set_value(option).run()

    assert len(app.exception) == 0

    print("[PASS]", option)


print("\n===== VERIFYING DISPLAYED RESEARCH METRICS =====")

app.sidebar.radio[0].set_value(
    "Research overview"
).run()

metrics = {
    metric.label: str(metric.value)
    for metric in app.metric
}

assert metrics["V5 Average Precision"] == "41.79%"

assert metrics[
    "Independent prediction targets"
] == "270,433"

assert metrics["Live vehicle trials (V4)"] == "168"

assert metrics["Offline recovery replays"] == "2,240"

print("[PASS] All four overview metrics verified")


print("\n===== VERIFYING SCIENTIFIC CLAIM BOUNDARIES =====")

assessment = read_json(
    ROOT / "Results/v5/final_limitation_assessment"
    / "verification.json"
)

novelty = read_json(
    ROOT / "Results/v5/novelty_assessment"
    / "verification.json"
)

recovery = read_json(
    ROOT / "Results/v5/final_recovery_assessment"
    / "verification.json"
)

manuscript = read_json(
    ROOT / "Results/v5/manuscript"
    / "verification.json"
)

assert assessment["predictive_improvement_supported"]

assert assessment["v5_average_precision"] > (
    assessment["v4_average_precision"]
)

assert assessment["v5_vs_v4_ci_lower"] > 0

assert novelty["global_novelty_verified"] is False

assert recovery["recovery_availability_resolved"] is False

assert recovery["v5_live_recovery_superiority_established"] is False

assert manuscript["manuscript_submission_ready"] is False

assert manuscript["real_world_safety_certified"] is False

print("[PASS] Supported predictive improvement retained")
print("[PASS] Unsupported superiority claims excluded")
print("[PASS] Manuscript submission limitations retained")


print("\n===== PREPARING FINAL V5 ARTIFACT MANIFEST =====")

folders = [
    "Scripts/v5",
    "Configs/v5",
    "Models/v5",
    "Datasets/raw/v5",
    "Datasets/processed/v5",
    "Results/v5",
    "Dashboard/v5",
    "Documentation/v5",
    "Tests/v5"
]

artifact_manifest = {}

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

        if relative.parts[:3] == (
            "Results", "v5", "final_integrity"
        ):

            continue

        if "__pycache__" in relative.parts:
            continue

        if any(
            part.startswith(".")
            for part in relative.parts
        ):

            continue

        if path.suffix in {
            ".pyc",
            ".tmp",
            ".part",
            ".partial"
        }:

            continue

        artifact_manifest[
            relative.as_posix()
        ] = {
            "sha256": sha(path),
            "size_bytes": path.stat().st_size
        }

        count += 1

    print("[PASS]", folder, ":", count, "files")


assert artifact_manifest

total_bytes = sum(
    item["size_bytes"]
    for item in artifact_manifest.values()
)

write_json(
    OUT / "v5_artifact_manifest.json",
    artifact_manifest
)

print(
    "[PASS] Final V5 artifact inventory:",
    len(artifact_manifest)
)


print("\n===== FINAL SOURCE INTEGRITY RECHECK =====")

for name, path in manifest_paths.items():

    assert verify_hash_map(path) == protected_counts[name]

for name, item in dashboard_manifest.items():

    assert sha(
        ROOT / item["path"]
    ) == item["sha256"]

for filename, expected in expected_manuscript_hashes.items():

    assert sha(MANUSCRIPT / filename) == expected

print("[PASS] Previously frozen sources remain unchanged")


verification = {
    "completed_implementation_step": 101,
    "previous_research_artifacts_verified": (
        protected_counts["previous_research"]
    ),
    "frozen_v4_artifacts_verified": (
        protected_counts["frozen_v4"]
    ),
    "frozen_v5_artifacts_verified": (
        protected_counts["frozen_v5"]
    ),
    "previous_final_archives_verified": len(archives),
    "original_repository_commit_verified": True,
    "original_repository_tracked_changes": False,
    "recent_source_manifests_verified": len(recent_counts),
    "manuscript_files_verified": len(expected_manuscript_hashes),
    "windows_manuscript_exports_verified": True,
    "dashboard_pages_verified": len(verified_pages),
    "dashboard_filters_verified": len(options),
    "dashboard_sources_verified": len(dashboard_manifest),
    "dashboard_metrics_verified": True,
    "v5_artifacts_frozen_for_packaging": len(artifact_manifest),
    "v5_artifact_size_mb": round(
        total_bytes / (1024 * 1024), 2
    ),
    "predictive_improvement_supported": True,
    "recovery_availability_resolved": False,
    "global_novelty_verified": False,
    "real_world_safety_certified": False,
    "manuscript_submission_ready": False,
    "new_simulations_executed": 0,
    "models_retrained": False,
    "protected_research_unchanged": True,
    "ready_for_final_research_packaging": True,
    "all_implementation_checks_passed": True
}

write_json(
    OUT / "verification.json",
    verification
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 101 FINAL PROJECT VERIFICATION COMPLETED")
print("=" * 65)
