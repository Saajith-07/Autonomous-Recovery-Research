import csv
import json
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path.cwd()

PROTOCOL = ROOT / "Results/v4/independent_protocol"
OUT = ROOT / "Datasets/processed/v4/independent_schedules"

FREEZE = OUT / "schedule_freeze.json"

N = 1200

FAMILIES = [
    "geometric_dropout",
    "loglogistic_renewal",
    "refractory_hazard_ramp",
    "asynchronous_common_shocks"
]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def field(row, *names):
    for name in names:
        if name in row and row[name] != "":
            return row[name]
    raise KeyError((names, list(row)))

def generate(family, seed):

    rng = np.random.default_rng(seed)

    severity = np.zeros((N, 3), dtype=np.float32)
    mode = np.zeros((N, 3), dtype=np.int8)

    def event(sensor, start, duration, dropout):

        end = min(N, start + duration)

        if end <= start:
            return

        if dropout:
            values = np.ones(end-start, dtype=np.float32)
            event_mode = 1
        else:
            values = rng.uniform(
                0.55, 0.95, end-start
            ).astype(np.float32)

            event_mode = 2

        replace = values >= severity[start:end, sensor]

        severity[start:end, sensor] = np.maximum(
            severity[start:end, sensor], values
        )

        region = mode[start:end, sensor]
        region[replace] = event_mode

    if family == "asynchronous_common_shocks":

        start = int(rng.integers(70, 130))

        while start < N - 20:

            affected = rng.choice(
                3,
                size=int(rng.integers(1, 4)),
                replace=False
            )

            for sensor in affected:

                delay = int(rng.integers(0, 16))
                duration = int(rng.integers(4, 31))

                event(
                    sensor,
                    start + delay,
                    duration,
                    rng.random() < 0.65
                )

            start += int(rng.integers(30, 111))

    else:

        for sensor in range(3):

            start = int(rng.integers(65, 150))

            dropout_rate = rng.uniform(0.015, 0.045)
            scale = rng.uniform(25, 90)
            shape = rng.uniform(1.2, 2.6)

            while start < N - 20:

                duration = int(rng.integers(4, 26))

                event(
                    sensor,
                    start,
                    duration,
                    family == "geometric_dropout"
                    or rng.random() < 0.6
                )

                if family == "geometric_dropout":

                    gap = int(rng.geometric(dropout_rate))

                elif family == "loglogistic_renewal":

                    u = rng.uniform(0.001, 0.999)

                    gap = int(np.clip(
                        scale * (u / (1-u)) ** (1/shape),
                        1,
                        400
                    ))

                elif family == "refractory_hazard_ramp":

                    gap = 1

                    while gap < 400:

                        hazard = min(
                            0.18,
                            0.001 + max(0, gap-10) * 0.0014
                        )

                        if rng.random() < hazard:
                            break

                        gap += 1

                else:
                    raise ValueError(family)

                start += duration + gap

    active = severity >= 0.5

    onset = active & ~np.vstack([
        np.zeros((1, 3), dtype=bool),
        active[:-1]
    ])

    return severity, mode, active, onset

def main():

    manifest = PROTOCOL / "fault_schedule_manifest.csv"

    with manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 120

    if FREEZE.exists():

        frozen = json.loads(FREEZE.read_text())

        assert sha(manifest) == frozen["manifest_sha256"]
        assert sha(Path(__file__)) == frozen["generator_sha256"]

        for entry in frozen["schedules"]:

            path = ROOT / entry["path"]

            assert sha(path) == entry["sha256"]

        print("[PASS] All 120 frozen schedules unchanged")

        return

    inventory = []
    parents = {}

    for row in rows:

        parent = field(
            row,
            "parent_episode_id",
            "parent_id",
            "parent_episode",
            "episode_id",
            "scenario_id"
        )

        family = field(
            row,
            "fault_family",
            "family",
            "scenario"
        )

        seed = int(field(
            row,
            "fault_seed",
            "schedule_seed",
            "seed"
        ))

        assert family in FAMILIES

        severity, mode, active, onset = generate(
            family, seed
        )

        assert severity.shape == (1200, 3)
        assert active.any()
        assert onset.any()

        path = OUT / (parent + "__" + family + ".npz")

        assert not path.exists()

        np.savez_compressed(
            path,
            severity=severity,
            fault_mode=mode,
            failure_active=active,
            failure_onset=onset
        )

        inventory.append({
            "parent_episode_id": parent,
            "fault_family": family,
            "seed": seed,
            "path": str(path.relative_to(ROOT)),
            "sha256": sha(path),
            "fault_sensor_frames": int(active.sum())
        })

        parents.setdefault(parent, set()).add(family)

        print(
            "[PASS]",
            parent,
            family,
            "| Fault sensor-frames:",
            active.sum()
        )

    assert len(parents) == 30

    assert all(
        families == set(FAMILIES)
        for families in parents.values()
    )

    assert len({
        entry["seed"] for entry in inventory
    }) == 120

    report = {
        "manifest_sha256": sha(manifest),
        "generator_sha256": sha(Path(__file__)),
        "collector_sha256": sha(
            ROOT / "Scripts/v4/collect_independent_episode.py"
        ),
        "independent_parents": 30,
        "fault_schedules": 120,
        "schedules": inventory
    }

    FREEZE.write_text(json.dumps(report, indent=4))

    print("[PASS] All fault schedules frozen before collection")

if __name__ == "__main__":
    main()
