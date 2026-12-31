import os
import sys
import csv
import json
import time
import fcntl
import hashlib
import argparse
import subprocess

from datetime import datetime

from pathlib import Path

ROOT = Path.cwd()

PROTOCOL = (
    ROOT / "Results/v5/independent_prediction_protocol"
)

OUT = (
    ROOT / "Results/v5/independent_prediction_collection"
)

RAW = (
    ROOT / "Datasets/raw/v5/final_independent_prediction"
)

COLLECTOR = (
    ROOT / "Scripts/v5/collect_final_mixed_motion.py"
)

RUNNER = Path(__file__).resolve()

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit",
    type=int,
    default=30
)

args = parser.parse_args()

assert args.limit > 0

OUT.mkdir(parents=True, exist_ok=True)

RAW.mkdir(parents=True, exist_ok=True)

incomplete = RAW / "_incomplete"

incomplete.mkdir(exist_ok=True)

lock = (OUT / ".runner.lock").open("w")

try:

    fcntl.flock(
        lock,
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )

except BlockingIOError:

    raise SystemExit(
        "Independent collection already running"
    )


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def load(path):

    return json.loads(path.read_text())


def save(path, payload):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(payload, indent=4)
    )

    temporary.replace(path)


def verify(inventory):

    for path, expected in inventory.items():

        assert sha(ROOT / path) == expected, path


frozen = load(
    PROTOCOL / "frozen_artifacts.json"
)

verify(frozen)

print("[PASS] All frozen experimental artifacts verified")

implementation_path = (
    OUT / "amended_collection_implementation.json"
)

implementation = {
    str(COLLECTOR.relative_to(ROOT)): sha(COLLECTOR),
    str(RUNNER.relative_to(ROOT)): sha(RUNNER)
}

if implementation_path.exists():

    assert load(implementation_path) == implementation

else:

    save(implementation_path, implementation)

verify(implementation)

print("[PASS] Independent collection implementation frozen")

with (PROTOCOL / "parent_manifest.csv").open() as file:

    plan = list(csv.DictReader(file))

assert len(plan) == 30

assert len({
    row["parent_episode_id"]
    for row in plan
}) == 30

assert {
    int(row["seed"]) for row in plan
} == set(range(701, 731))

assert all(
    row["split"] == "final_independent"
    for row in plan
)

verified_path = OUT / "verified_collection.json"

verified = (
    load(verified_path)
    if verified_path.exists()
    else {}
)

assert set(verified).issubset({
    row["parent_episode_id"]
    for row in plan
})


def verify_episode(entry):

    parent = entry["parent_episode_id"]

    folder = RAW / parent

    report_path = folder / "results.json"

    telemetry_path = folder / "sensor_telemetry.csv"

    report = load(report_path)

    assert report["all_passed"]

    assert report["run_id"] == parent

    assert int(report["seed"]) == int(entry["seed"])

    assert str(
        report["map"]
    ).split("/")[-1] == entry["map"]

    assert report["weather"] == entry["weather"]

    assert report["collection_scope"] == "final_independent"

    assert report["recorded_frames"] == 1200

    # Actual motion coverage is recorded, not an exclusion criterion.

    assert not report["injected_faults"]

    assert not report["callback_errors"]

    assert not report["cleanup_errors"]

    with telemetry_path.open() as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == 1200

    assert len({
        row["frame"] for row in rows
    }) == 1200

    assert all(
        row["episode_id"] == parent
        for row in rows
    )

    steps = [
        int(row["step"])
        for row in rows
    ]

    assert all(
        b - a == 1
        for a, b in zip(steps, steps[1:])
    )

    speeds = [
        float(row["speed_kmh"])
        for row in rows
    ]

    stationary = sum(
        speed <= 0.5
        for speed in speeds
    )

    moving = sum(
        speed >= 5.0
        for speed in speeds
    )

    assert bool(report["motion_coverage_verified"]) == (
        stationary >= 200 and moving >= 200
    )

    assert stationary == report["stationary_frames"]

    assert moving == report["moving_frames"]

    return {
        "parent_episode_id": parent,
        "seed": int(entry["seed"]),
        "map": entry["map"],
        "weather": entry["weather"],
        "split": "final_independent",
        "recorded_frames": len(rows),
        "stationary_frames": stationary,
        "moving_frames": moving,
        "synchronization_rate":
            report["synchronization_rate"],
        "collision_count":
            report["collision_count"],
        "telemetry_sha256":
            sha(telemetry_path),
        "report_sha256":
            sha(report_path)
    }


def progress():

    count = len(verified)

    report = {
        "completed_parents": count,
        "planned_parents": 30,
        "remaining_parents": 30 - count,
        "recorded_control_frames": sum(
            row["recorded_frames"]
            for row in verified.values()
        ),
        "stationary_frames": sum(
            row["stationary_frames"]
            for row in verified.values()
        ),
        "moving_frames": sum(
            row["moving_frames"]
            for row in verified.values()
        ),
        "technical_failure_attempts": len([
            path for path in incomplete.iterdir()
            if path.is_dir() and path.name not in ['v5final_Town02_702__20261227_153049_039693', 'v5final_Town02_702__20261227_153224_821872']
        ]),
        "motion_qualified_parents": sum(
            row["stationary_frames"] >= 200
            and row["moving_frames"] >= 200
            for row in verified.values()
        ),
        "motion_coverage_failed_parents": sum(
            row["stationary_frames"] < 200
            or row["moving_frames"] < 200
            for row in verified.values()
        ),
        "reclassified_motion_coverage_attempts": 2,
        "completed_percent": count / 30 * 100,
        "all_collection_completed": count == 30,
        "collection_scope": "final_independent"
    }

    save(
        OUT / "progress.json",
        report
    )

    print(
        json.dumps(report, indent=4),
        flush=True
    )

    return report


def archive_failure(parent, reason):

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    destination = incomplete / (
        parent + "__" + stamp
    )

    folder = RAW / parent

    if folder.exists():

        folder.rename(destination)

    else:

        destination.mkdir()

    save(
        destination / "technical_failure.json",
        {
            "parent_episode_id": parent,
            "reason": str(reason),
            "scope": "technical_failure",
            "timestamp": stamp
        }
    )

    print(
        "[PRESERVED]",
        destination,
        flush=True
    )


print("===== VERIFYING PREVIOUSLY COLLECTED PARENTS =====")

for entry in plan:

    parent = entry["parent_episode_id"]

    if parent in verified:

        assert verify_episode(entry) == verified[parent]

        print("[RESUME] Verified:", parent)

new_count = 0

for index, entry in enumerate(plan, start=1):

    parent = entry["parent_episode_id"]

    if parent in verified:

        continue

    if new_count >= args.limit:

        break

    print(
        "\n===== INDEPENDENT PARENT {}/30: {} =====".format(
            index, parent
        ),
        flush=True
    )

    if (RAW / parent).exists():

        try:

            result = verify_episode(entry)

        except Exception as exc:

            archive_failure(
                parent,
                "Incomplete existing recording: " + str(exc)
            )

        else:

            verified[parent] = result

            save(verified_path, verified)

            new_count += 1

            progress()

            continue

    attempts = len(
        list(
            incomplete.glob(parent + "__*")
        )
    )

    if attempts >= 3:

        raise SystemExit(
            "Technical retry limit reached for " + parent
        )

    environment = os.environ.copy()

    environment.update({
        "TEST_ID": parent,
        "TEST_SEED": entry["seed"],
        "TEST_MAP": entry["map"],
        "TEST_WEATHER": entry["weather"]
    })

    started = time.perf_counter()

    try:

        subprocess.run(
            [
                sys.executable,
                "-u",
                str(COLLECTOR)
            ],
            cwd=str(ROOT),
            env=environment,
            check=True
        )

        result = verify_episode(entry)

    except KeyboardInterrupt:

        progress()

        raise SystemExit(
            "Collection paused. Existing files preserved."
        )

    except Exception as exc:

        archive_failure(parent, exc)

        progress()

        raise SystemExit(
            "Technical failure. Check CARLA and resume."
        )

    verified[parent] = result

    save(verified_path, verified)

    new_count += 1

    print(
        "[PASS] Independent episode verified:",
        parent,
        "| Seconds:",
        round(time.perf_counter() - started, 2),
        flush=True
    )

    progress()

verify(frozen)
verify(implementation)

print("[PASS] Frozen protocol and collector unchanged")

status = progress()

if status["all_collection_completed"]:

    assert status["recorded_control_frames"] == 36000

    save(
        OUT / "verification.json",
        {
            "completed_implementation_step": "89B",
            **status,
            "all_collection_checks_passed": True,
            "frozen_artifacts_unchanged": True,
            "model_retraining_performed": False
        }
    )

    print("STEP 89B COLLECTION COMPLETED SUCCESSFULLY")

else:

    print("STEP 89B PARTIAL COLLECTION VERIFIED")
