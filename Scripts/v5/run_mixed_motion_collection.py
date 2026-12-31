import os
import sys
import csv
import json
import fcntl
import hashlib
import argparse
import subprocess

from pathlib import Path
from datetime import datetime

ROOT = Path.cwd()

OUT = ROOT / "Results/v5/mixed_motion_collection"

RAW = ROOT / "Datasets/raw/v5/mixed_motion_development"

PROTOCOL = ROOT / "Configs/v5/mixed_motion_development.json"

COLLECTOR = ROOT / "Scripts/v5/collect_mixed_motion.py"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit", type=int, default=2
)

args = parser.parse_args()

assert args.limit > 0


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def atomic_json(path, value):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(value, indent=4)
    )

    temporary.replace(path)


lock = (OUT / "collection.lock").open("a")

fcntl.flock(
    lock,
    fcntl.LOCK_EX | fcntl.LOCK_NB
)

protocol = json.loads(PROTOCOL.read_text())

plan = protocol["scenarios"]

assert len(plan) == 20

assert len({
    entry["episode_id"] for entry in plan
}) == 20

assert {
    entry["seed"] for entry in plan
} == set(range(601, 621))


def verify_frozen():

    for path, expected in protocol[
        "source_hashes"
    ].items():

        assert sha(ROOT / path) == expected, path

    print("[PASS] Frozen collection implementation verified")


verify_frozen()

ledger_path = OUT / "verified_collection.json"

ledger = (
    json.loads(ledger_path.read_text())
    if ledger_path.exists()
    else {}
)


def verify_episode(entry):

    folder = RAW / entry["episode_id"]

    report_path = folder / "results.json"

    data_path = folder / "sensor_telemetry.csv"

    if not report_path.exists() or not data_path.exists():

        raise RuntimeError("Missing collection outputs")

    report = json.loads(report_path.read_text())

    with data_path.open(newline="") as file:

        rows = list(csv.DictReader(file))

    assert report["all_passed"]

    assert report["recorded_frames"] == 1200

    assert report["run_id"] == entry["episode_id"]

    assert report["collection_scope"] == "development_only"

    assert report["motion_coverage_verified"]

    assert not report["callback_errors"]
    assert not report["cleanup_errors"]

    assert len(rows) == 1200

    assert [
        int(row["step"]) for row in rows
    ] == list(range(1200))

    stationary = 0
    moving = 0

    for row in rows:

        step = int(row["step"])

        assert row["episode_id"] == entry["episode_id"]

        assert int(row["seed"]) == entry["seed"]

        assert row["map"].endswith(entry["map"])

        assert row["weather"] == entry["weather"]

        assert int(row["injected_fault"]) == 0

        assert int(row["commanded_stop"]) == int(
            step % 300 >= 180
        )

        speed = float(row["speed_kmh"])

        stationary += int(speed <= 0.5)
        moving += int(speed >= 5.0)

    assert stationary == report["stationary_frames"]

    assert moving == report["moving_frames"]

    assert stationary >= 200
    assert moving >= 200

    return {
        **entry,
        "recorded_frames": len(rows),
        "stationary_frames": stationary,
        "moving_frames": moving,
        "synchronization_rate":
            report["synchronization_rate"],
        "collision_count": report["collision_count"],
        "telemetry_sha256": sha(data_path),
        "report_sha256": sha(report_path)
    }


def archive(folder):

    if not folder.exists():

        return

    destination = RAW / "_incomplete"

    destination.mkdir(exist_ok=True)

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    saved = destination / (
        folder.name + "__" + stamp
    )

    folder.rename(saved)

    print("[PRESERVED]", saved)


def save_progress():

    progress = {
        "completed_parents": len(ledger),
        "planned_parents": 20,
        "remaining_parents": 20 - len(ledger),
        "completed_training_parents": sum(
            row["split"] == "train"
            for row in ledger.values()
        ),
        "completed_validation_parents": sum(
            row["split"] == "validation"
            for row in ledger.values()
        ),
        "recorded_control_frames": 1200 * len(ledger),
        "stationary_frames": sum(
            row["stationary_frames"]
            for row in ledger.values()
        ),
        "moving_frames": sum(
            row["moving_frames"]
            for row in ledger.values()
        ),
        "technical_failure_attempts": len(
            list((RAW / "_incomplete").glob("*"))
        ),
        "all_collection_completed": len(ledger) == 20,
        "development_only": True
    }

    atomic_json(ledger_path, ledger)

    atomic_json(
        OUT / "progress.json", progress
    )

    print(json.dumps(progress, indent=4))

    return progress


collected = 0

for index, entry in enumerate(plan, 1):

    parent = entry["episode_id"]

    folder = RAW / parent

    if parent in ledger:

        assert verify_episode(entry) == ledger[parent]

        print("[RESUME] Verified parent preserved:", parent)

        continue

    if collected >= args.limit:

        break

    if folder.exists():

        try:

            recovered = verify_episode(entry)

        except Exception:

            archive(folder)

        else:

            ledger[parent] = recovered

            save_progress()

            print("[RECOVERED] Existing complete data verified")

            continue

    previous_attempts = len(
        list(
            (RAW / "_incomplete").glob(parent + "__*")
        )
    )

    if previous_attempts >= 3:

        raise RuntimeError(
            "Technical retry limit exhausted for " + parent
        )

    env = os.environ.copy()

    env.update({
        "DEV_ID": parent,
        "DEV_MAP": entry["map"],
        "DEV_WEATHER": entry["weather"],
        "DEV_SEED": str(entry["seed"])
    })

    print(
        "\n===== DEVELOPMENT PARENT {}/20: {} =====".format(
            index, parent
        ),
        flush=True
    )

    try:

        subprocess.run(
            [sys.executable, "-u", str(COLLECTOR)],
            cwd=str(ROOT),
            env=env,
            check=True
        )

        result = verify_episode(entry)

    except (Exception, KeyboardInterrupt):

        archive(folder)

        save_progress()

        raise

    ledger[parent] = result

    collected += 1

    save_progress()

    print("[PASS] Mixed-motion evidence verified")

verify_frozen()

progress = save_progress()

if progress["all_collection_completed"]:

    print("STEP 88B COLLECTION COMPLETED SUCCESSFULLY")

else:

    print("STEP 88B PARTIAL COLLECTION VERIFIED")
