import json
import hashlib
import shutil
import subprocess
import zipfile

from datetime import datetime
from pathlib import Path, PurePosixPath

ROOT = Path.cwd()

DESTINATION = Path(
    "/mnt/a/Autonomous_Recovery_Research/Final_Deliverables"
)

ORIGINAL = (
    DESTINATION /
    "20261223_234632" /
    "Autonomous_Recovery_Research_Final.zip"
)

ORIGINAL_SHA256 = (
    "3463d9f3002cc4adaf0d7767b674f846dfb514d9cbb7e1fda957087799cd7e1c"
)

def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def passed(message):
    print("[PASS]", message, flush=True)

print("=" * 65)
print("FINAL EXPANDED RESEARCH PROJECT VERIFICATION")
print("=" * 65)

print("\n===== ORIGINAL PROJECT PROTECTION =====")

assert ORIGINAL.is_file(), str(ORIGINAL)
assert sha256(ORIGINAL) == ORIGINAL_SHA256

passed("Original Step 36 ZIP unchanged")

# Preserve the original research repository.

repo = ROOT / "Baselines/Dynamic_Simplex"

commit = subprocess.check_output(
    ["git", "-C", str(repo), "rev-parse", "HEAD"],
    text=True
).strip()

assert commit == (
    "cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb"
)

status = subprocess.check_output(
    ["git", "-C", str(repo), "status", "--porcelain"],
    text=True
).strip()

assert status == ""

passed("Original Dynamic Simplex repository unchanged")

print("\n===== TRAINED MODEL INTEGRITY =====")

models = {
    "Models/proposed/history_aware_recurrence.joblib":
        "9306f9daebe92179fdde64cea3a5dd416c439c2f26302e4769c0f9405d1cee02",

    "Models/v2/robust_predictor.joblib":
        "17b0609cf639fdf07bf5b59cf104d61fe014a76e9d0554cd492bfdd6d0416d6f"
}

for filename, expected in models.items():
    assert sha256(ROOT / filename) == expected
    passed(filename)

print("\n===== EXPERIMENTAL EVIDENCE VERIFICATION =====")

vehicle = read_json(
    "Results/v2/vehicle_trials/verification.json"
)

analysis = read_json(
    "Results/v2/independent_analysis/verification.json"
)

publication = read_json(
    "Documentation/v2/publication/publication_readiness.json"
)

assert vehicle["all_technical_checks_passed"]
assert vehicle["completed_trials"] == 18
assert vehicle["independent_route_scenarios"] == 6

assert analysis["all_verification_checks_passed"]
assert analysis["matched_prediction_targets"] == 6441
assert analysis["bootstrap_replicates"] == 1000
assert not analysis["model_retraining"]
assert not analysis["threshold_modification"]

assert publication["implementation_checks_passed"]
assert publication["new_publication_figures"] == 4
assert publication["exported_figure_files"] == 12

passed("All 18 extended CARLA trials verified")
passed("All 6 independent route scenarios verified")
passed("Matched prediction and statistical evidence verified")
passed("Publication evidence verified")

print("\n===== DASHBOARD FILE VERIFICATION =====")

dashboard_files = [
    "Dashboard/app.py",
    "Dashboard/model_panel.py",
    "Dashboard/interactive_fault_worker.py",
    "Dashboard/live_trace_reader.py",
    "Dashboard/pages/39_Interactive_Fault_Injection.py",
    "Dashboard/pages/40_Live_CARLA_Monitor.py",
    "Dashboard/pages/41_Simulation_Replay.py",
    "Dashboard/tests/test_dashboard_integration.py"
]

for filename in dashboard_files:
    path = ROOT / filename

    assert path.is_file(), filename

    compile(
        path.read_text(),
        str(path),
        "exec"
    )

    passed(filename)

print("\n===== PUBLICATION FIGURE VERIFICATION =====")

figures = ROOT / "Results/v2/publication_figures"

for extension in ("png", "pdf", "svg"):
    files = list(figures.glob("*." + extension))

    assert len(files) == 4

    for path in files:
        assert path.stat().st_size > 0

    passed("Four " + extension.upper() + " figures verified")

print("\n===== FINAL PROJECT DOCUMENTATION =====")

readme = """# Autonomous Recovery Research - Expanded Project

## Project Title

History-Aware Sensor Failure Recurrence Prediction and
Risk-Aware Recovery Framework for Autonomous Vehicles

## Institution

Vignan's Lara Institute of Technology and Science
Department of Allied Computer Science and Engineering

## Team Members

- SK. Saajith - 23FE1A4450
- M. Prem Sai - 23FE1A4434
- Shaik Mahamood Anzar - 24FE5A4406
- A. Karthikeya Girindra - 23FE1A4403

## Project Guide

Ch. Hemanth Kumar
Assistant Professor

## Package Contents

- Original verified Step 36 research archive contents
- Original datasets and trained prediction models
- Original and expanded experiment scripts
- Streamlit research dashboard
- Interactive sensor fault injection
- Live CARLA monitoring and recorded simulation replay
- Adaptive recovery development
- Augmented recurrence prediction model
- Multi-objective recovery optimization
- Original Dynamic Simplex reproduction audit
- Extended independent CARLA vehicle trials
- Statistical analysis and confidence intervals
- Research manuscript evidence and literature candidates
- Publication figures and integrity manifest

## Environments

The project was developed on Ubuntu 22.04 under WSL2.

- carla37: CARLA 0.9.10 client
- simplex_baseline: legacy Dynamic Simplex dependencies
- research311: research and prediction models
- dashboard311: Streamlit dashboard

Use the saved environment and requirements files to recreate
these environments before running the relevant modules.

CARLA simulator binaries and installed Python environments
are not distributed in this archive.

## Launching the Dashboard

From the extracted project root, after recreating dashboard311:

micromamba run -n dashboard311 python -m streamlit run Dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true

Open http://localhost:8501 in a browser.

Recorded evidence and simulation replay do not require a GPU
or a running CARLA simulator.

Model inference may also require research311.
Live simulation requires a separately installed CARLA 0.9.10
server and machine-specific connection configuration.

Some historical scripts, tests and logs contain original
machine-specific paths. Update these for a different computer.
The original archive integrity test requires the original ZIP.

## Final Model Selection

The original V1 history-aware prediction and recovery policy
is retained as the selected research configuration.

The V2 augmented predictor and conservative recovery policy
are retained as experimental alternatives.

They are not claimed to outperform V1 on independent tests.

## Research Limitations

- Synthetic telemetry-level sensor faults.
- Limited independent driving scenarios.
- Original Dynamic Simplex system not fully reproduced.
- Required original LBC and VAE checkpoints unavailable locally.
- Safety and availability trade-offs remain unresolved.
- V2 unseen-fault prediction superiority was not established.
- Experimental recovery costs depend on assumed weights.
- Incomplete simulator attempts are excluded from completed
  trial comparisons, but archived evidence is preserved.
- Full-text literature review and novelty verification pending.
- No real-world autonomous vehicle safety certification.
- Conference acceptance and peer review are not established.

## Integrity

EXPANDED_MANIFEST_SHA256.json records the SHA256 checksum
of each archived source and evidence file.

The original Step 36 archive contents were retained without
modifying their contents.
"""

(ROOT / "README_Expanded_Project.md").write_text(readme)

passed("Expanded project documentation created")

print("\n===== PREPARING EXPANDED FILE INVENTORY =====")

new_roots = [
    "Dashboard",
    "Scripts/v2",
    "Models/v2",
    "Configs/v2",
    "Results/v2",
    "Datasets/processed/v2_augmentation",
    "Documentation/v2",
    "Documentation/dashboard"
]

new_files = {
    "README_Expanded_Project.md":
        ROOT / "README_Expanded_Project.md"
}

for directory in new_roots:

    folder = ROOT / directory

    assert folder.is_dir(), directory

    count = 0

    for path in sorted(folder.rglob("*")):

        if not path.is_file() or path.is_symlink():
            continue

        relative = path.relative_to(ROOT)

        if any(
            part.startswith(".") or part == "__pycache__"
            for part in relative.parts
        ):
            continue

        if path.suffix.lower() in {
            ".pyc", ".pyo", ".lock", ".tmp"
        }:
            continue

        if path.name.lower() in {
            "credentials.json",
            "secrets.toml",
            "token.json",
            "id_rsa",
            "id_ed25519"
        }:
            continue

        new_files[relative.as_posix()] = path
        count += 1

    print(directory, ":", count, "files")

print("New source and evidence files:", len(new_files))

print("\n===== CREATING FINAL EXPANDED ZIP =====")

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

output = DESTINATION / timestamp

output.mkdir(parents=True, exist_ok=False)

archive = (
    output /
    "Autonomous_Recovery_Research_Expanded_Final.zip"
)

temporary = output / "expanded_project.tmp.zip"

manifest_name = "EXPANDED_MANIFEST_SHA256.json"

manifest = {}
original_entries = {}

try:

    with zipfile.ZipFile(ORIGINAL, "r") as old:

        assert old.testzip() is None

        with zipfile.ZipFile(
            temporary,
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
            allowZip64=True
        ) as new:

            for info in old.infolist():

                if info.is_dir():
                    continue

                name = info.filename
                relative = PurePosixPath(name)

                assert not relative.is_absolute()
                assert ".." not in relative.parts
                assert "\\" not in name
                assert name != manifest_name
                assert name not in original_entries

                data = old.read(info)

                digest = hashlib.sha256(data).hexdigest()

                new.writestr(name, data)

                original_entries[name] = digest
                manifest[name] = digest

            passed(
                str(len(original_entries)) +
                " original archive entries preserved"
            )

            for name, path in sorted(new_files.items()):

                digest = sha256(path)

                if name in manifest:
                    assert manifest[name] == digest, (
                        "Conflicting archived file: " + name
                    )
                    continue

                new.write(path, arcname=name)
                manifest[name] = digest

            required_prefixes = [
                "Datasets/",
                "Models/",
                "Scripts/",
                "Results/",
                "Configs/",
                "Documentation/",
                "Dashboard/"
            ]

            for prefix in required_prefixes:
                assert any(
                    name.startswith(prefix)
                    for name in manifest
                ), prefix

            new.writestr(
                manifest_name,
                json.dumps(
                    {
                        "original_archive_sha256":
                            ORIGINAL_SHA256,
                        "files": manifest
                    },
                    indent=2,
                    sort_keys=True
                )
            )

    print("\n===== FINAL ZIP INTEGRITY VERIFICATION =====")

    with zipfile.ZipFile(temporary, "r") as final:

        assert final.testzip() is None

        assert len(final.namelist()) == len(manifest) + 1

        assert set(final.namelist()) == (
            set(manifest) | {manifest_name}
        )

        for name, expected in manifest.items():

            digest = hashlib.sha256()

            with final.open(name) as file:

                for chunk in iter(
                    lambda: file.read(1024 * 1024),
                    b""
                ):
                    digest.update(chunk)

            assert digest.hexdigest() == expected, name

        for name, digest in original_entries.items():
            assert manifest[name] == digest

    temporary.rename(archive)

except Exception:

    if temporary.exists():
        temporary.unlink()

    raise

passed("ZIP CRC verification")
passed("Every archived file checksum verified")
passed("Original research evidence preserved")

assert sha256(ORIGINAL) == ORIGINAL_SHA256

shutil.copy2(
    ROOT / "README_Expanded_Project.md",
    output / "README_Expanded_Project.md"
)

report = {
    "planned_implementation_steps": 50,
    "original_archive_preserved": True,
    "original_archived_entries": len(original_entries),
    "total_archived_source_and_evidence_files": len(manifest),
    "new_archived_files": len(manifest) - len(original_entries),
    "extended_live_trials": 18,
    "independent_route_scenarios": 6,
    "extended_control_steps": 10800,
    "matched_prediction_targets": 6441,
    "publication_figures_total": 14,
    "publication_figure_exports_total": 42,
    "selected_research_model": "original_v1",
    "v2_retained_for_experimental_comparison": True,
    "full_original_dynamic_simplex_reproduced": False,
    "real_world_safety_certified": False,
    "novelty_verified": False,
    "full_text_literature_review_pending": True,
    "conference_peer_review_completed": False,
    "zip_crc_verified": True,
    "all_archived_checksums_verified": True,
    "archive": str(archive),
    "archive_size_bytes": archive.stat().st_size,
    "archive_size_mb": round(
        archive.stat().st_size / 1_000_000, 2
    ),
    "archive_sha256": sha256(archive),
    "all_implementation_checks_passed": True
}

(output / "expanded_package_verification.json").write_text(
    json.dumps(report, indent=2)
)

(output / "SHA256.txt").write_text(
    report["archive_sha256"] +
    "  " +
    archive.name +
    "\n"
)

print(json.dumps(report, indent=2))

print("\n===== WINDOWS DELIVERABLE LOCATION =====")

print(
    "A:\\Autonomous_Recovery_Research\\"
    "Final_Deliverables\\" + timestamp
)

print("\n" + "=" * 65)
print("STEP 50 COMPLETED SUCCESSFULLY")
print("EXPANDED RESEARCH PACKAGE VERIFIED")
print("=" * 65)
