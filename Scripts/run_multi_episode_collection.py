import os
import sys
import csv
import json
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path.cwd()

DATASET = ROOT / "Datasets/raw/multi_episode"
ARCHIVE = DATASET / "_incomplete"

DATASET.mkdir(exist_ok=True, parents=True)
ARCHIVE.mkdir(exist_ok=True)

with open("Configs/episode_manifest.csv") as file:
    manifest = list(csv.DictReader(file))

def completed(episode):

    folder = DATASET / episode["episode_id"]

    report = folder / "results.json"
    telemetry = folder / "sensor_telemetry.csv"

    if not report.is_file() or not telemetry.is_file():
        return False

    try:

        with report.open() as file:
            result = json.load(file)

        with telemetry.open() as file:
            rows = list(csv.DictReader(file))

        expected = int(episode["ticks"])

        return (
            result["all_passed"]
            and result["recorded_frames"] == expected
            and len(rows) == expected
            and result["seed"] == int(episode["seed"])
            and result["weather"] == episode["weather"]
            and result["map"].split("/")[-1] == episode["map"]
            and result["split"] == episode["split"]
            and all(
                row["episode_id"] == episode["episode_id"]
                for row in rows
            )
        )

    except Exception:
        return False

print("=" * 65)
print("RESUMABLE MULTI-EPISODE CARLA COLLECTION")
print("=" * 65)

print("Total planned episodes:", len(manifest))

print(
    "Previously completed:",
    sum(completed(ep) for ep in manifest)
)

for index, episode in enumerate(manifest, 1):

    print("\n" + "=" * 65)
    print("EPISODE", index, "/", len(manifest))
    print("ID:", episode["episode_id"])
    print("Map:", episode["map"])
    print("Weather:", episode["weather"])
    print("Seed:", episode["seed"])
    print("Split:", episode["split"])
    print("=" * 65, flush=True)

    if completed(episode):

        print("[SKIP] Previously verified episode")
        continue

    directory = DATASET / episode["episode_id"]

    if directory.exists():

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        archived = ARCHIVE / (
            episode["episode_id"] + "_" + stamp
        )

        shutil.move(
            str(directory),
            str(archived)
        )

        print(
            "Incomplete episode preserved:",
            archived
        )

    environment = os.environ.copy()

    environment.update({
        "EPISODE_ID": episode["episode_id"],
        "EPISODE_SEED": episode["seed"],
        "EPISODE_MAP": episode["map"],
        "EPISODE_WEATHER": episode["weather"],
        "EPISODE_SPLIT": episode["split"],
        "EPISODE_TICKS": episode["ticks"]
    })

    result = subprocess.run(
        [
            sys.executable,
            "-u",
            "Scripts/collect_episode.py"
        ],
        env=environment
    )

    if result.returncode != 0:

        raise RuntimeError(
            "Episode stopped: " + episode["episode_id"]
            + ". Previously completed episodes are preserved."
        )

    if not completed(episode):

        raise RuntimeError(
            "Episode verification failed: "
            + episode["episode_id"]
        )

    print("[PASS] Episode saved and verified")

print("\n===== FINAL COLLECTION SUMMARY =====")

results = []

for episode in manifest:

    assert completed(episode)

    report = (
        DATASET
        / episode["episode_id"]
        / "results.json"
    )

    with report.open() as file:
        results.append(json.load(file))

summary = {
    "planned_episodes": len(manifest),
    "completed_episodes": len(results),
    "simulation_frames": sum(
        result["recorded_frames"]
        for result in results
    ),
    "sensor_observations_received": sum(
        sum(result["sensor_frames_received"].values())
        for result in results
    ),
    "valid_sensor_observations": sum(
        sum(result["sensor_frames_valid"].values())
        for result in results
    ),
    "synchronized_frames": sum(
        result["common_sensor_frames"]
        for result in results
    ),
    "total_distance_metres": sum(
        result["distance_travelled_m"]
        for result in results
    ),
    "collision_events": sum(
        result["collision_count"]
        for result in results
    ),
    "maps": sorted({
        result["map"]
        for result in results
    }),
    "weather_conditions": sorted({
        result["weather"]
        for result in results
    })
}

with (DATASET / "collection_summary.json").open("w") as file:
    json.dump(summary, file, indent=4)

print(json.dumps(summary, indent=4))

assert summary["completed_episodes"] == 40
assert summary["simulation_frames"] == 48000

print("\nALL PLANNED EPISODES COLLECTED")
