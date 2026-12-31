import os
import csv
import sys
import json
import time
import hashlib
import argparse
import subprocess
import fcntl

from pathlib import Path
from datetime import datetime

ROOT = Path.cwd()

PROTOCOL = ROOT / "Results/v4/independent_protocol"

RAW = ROOT / "Datasets/raw/v4/final_independent"

OUT = ROOT / "Results/v4/independent_collection"

COLLECTOR = ROOT / "Scripts/v4/collect_independent_episode.py"

FREEZE = (
    ROOT /
    "Datasets/processed/v4/independent_schedules/schedule_freeze.json"
)

def field(row, *names):
    for name in names:
        if name in row and row[name] != "":
            return row[name]
    raise KeyError((names, list(row)))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_schedule_freeze():

    frozen = json.loads(FREEZE.read_text())

    assert frozen["collector_sha256"] == sha(COLLECTOR)

    assert frozen["generator_sha256"] == sha(
        ROOT / "Scripts/v4/final_fault_schedules.py"
    )

    assert frozen["manifest_sha256"] == sha(
        PROTOCOL / "fault_schedule_manifest.csv"
    )

    for entry in frozen["schedules"]:
        assert sha(ROOT / entry["path"]) == entry["sha256"]

    print("[PASS] Frozen collection and fault schedules verified")

def verify_episode(entry):

    parent = entry["episode_id"]

    folder = RAW / parent

    report_path = folder / "results.json"

    csv_path = folder / "sensor_telemetry.csv"

    if not report_path.exists() or not csv_path.exists():
        return None

    try:

        report = json.loads(report_path.read_text())

        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))

        assert report["all_passed"]
        assert report["recorded_frames"] == 1200
        assert report["run_id"] == parent

        assert len(rows) == 1200

        assert [
            int(row["step"]) for row in rows
        ] == list(range(1200))

        assert len({
            row["frame"] for row in rows
        }) == 1200

        for row in rows:

            assert row["episode_id"] == parent
            assert int(row["seed"]) == entry["seed"]
            assert row["map"].endswith(entry["map"])
            assert row["weather"] == entry["weather"]
            assert int(row["injected_fault"]) == 0

        assert not report["callback_errors"]
        assert not report["cleanup_errors"]

        return dict(
            entry,
            recorded_frames=1200,
            synchronization_rate=report["synchronization_rate"],
            collision_count=report["collision_count"],
            distance_m=report["distance_travelled_m"],
            csv_sha256=sha(csv_path),
            report_sha256=sha(report_path)
        )

    except (
        AssertionError,
        ValueError,
        KeyError,
        OSError
    ):
        return None

def archive_incomplete(folder):

    if not folder.exists():
        return

    destination = RAW / "_incomplete"

    destination.mkdir(exist_ok=True)

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    target = destination / (folder.name + "_" + stamp)

    folder.rename(target)

    print("[PRESERVED] Incomplete attempt:", target)

def save_progress(plan):

    completed = []

    for entry in plan:

        result = verify_episode(entry)

        if result is not None:
            completed.append(result)

    progress = {
        "completed_parents": len(completed),
        "planned_parents": 30,
        "remaining_parents": 30-len(completed),
        "recorded_control_frames": 1200*len(completed),
        "technical_failure_attempts": len(list(
            (RAW / "_incomplete").glob("*")
        )),
        "completed_percent": 100*len(completed)/30,
        "all_collection_completed": len(completed) == 30
    }

    (OUT / "progress.json").write_text(
        json.dumps(progress, indent=4)
    )

    if completed:

        with (OUT / "verified_collection.csv").open(
            "w", newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(completed[0])
            )

            writer.writeheader()
            writer.writerows(completed)

    print(json.dumps(progress, indent=4), flush=True)

    return progress

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=30
    )

    args = parser.parse_args()

    assert args.limit > 0

    verify_schedule_freeze()

    with (
        PROTOCOL / "parent_episode_manifest.csv"
    ).open(newline="") as f:

        source = list(csv.DictReader(f))

    plan = []

    for row in source:

        plan.append({
            "episode_id": field(
                row,
                "parent_episode_id",
                "parent_id",
                "parent_episode",
                "episode_id",
                "scenario_id"
            ),
            "map": field(row, "map", "town"),
            "weather": field(row, "weather"),
            "seed": int(field(row, "seed", "route_seed", "parent_seed"))
        })

    assert len(plan) == 30

    assert len({
        entry["episode_id"] for entry in plan
    }) == 30

    assert {
        entry["seed"] for entry in plan
    } == set(range(401, 431))

    frozen = json.loads(FREEZE.read_text())

    assert {
        row["parent_episode_id"]
        for row in frozen["schedules"]
    } == {
        row["episode_id"] for row in plan
    }

    collected = 0

    for index, entry in enumerate(plan, 1):

        parent = entry["episode_id"]

        if verify_episode(entry) is not None:

            print("[SKIP] Verified episode:", parent)

            continue

        if collected >= args.limit:
            break

        folder = RAW / parent

        archive_incomplete(folder)

        print(
            "\n===== EPISODE {}/30: {} =====".format(
                index, parent
            ),
            flush=True
        )

        env = os.environ.copy()

        env.update({
            "FINAL_ID": parent,
            "FINAL_MAP": entry["map"],
            "FINAL_WEATHER": entry["weather"],
            "FINAL_SEED": str(entry["seed"])
        })

        started = time.monotonic()

        try:

            result = subprocess.run(
                [sys.executable, "-u", str(COLLECTOR)],
                env=env
            )

        except KeyboardInterrupt:

            archive_incomplete(folder)
            save_progress(plan)
            raise

        if (
            result.returncode != 0
            or verify_episode(entry) is None
        ):

            archive_incomplete(folder)

            save_progress(plan)

            raise RuntimeError(
                "Technical failure. Check CARLA and resume."
            )

        collected += 1

        print(
            "[PASS] Fresh parent episode verified:",
            parent,
            "| Seconds:",
            round(time.monotonic()-started, 2)
        )

        save_progress(plan)

    verify_schedule_freeze()

    progress = save_progress(plan)

    if progress["all_collection_completed"]:

        print("STEP 72 RAW COLLECTION COMPLETED SUCCESSFULLY")

    else:

        print("STEP 72 PARTIAL COLLECTION VERIFIED")

if __name__ == "__main__":

    with (OUT / "collection.lock").open("a") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        main()
