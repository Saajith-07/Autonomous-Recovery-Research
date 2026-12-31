import os
import sys
import csv
import json
import hashlib
import subprocess

from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()

OUT = ROOT / "Results/v2/vehicle_trials"

protocol = json.loads(
    (ROOT / "Configs/v2/vehicle_protocol.json").read_text()
)

for path, checksum in protocol["artifact_hashes"].items():

    assert hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest() == checksum

results = []

for scenario in protocol["scenarios"]:

    route_hashes = set()

    for policy in protocol["policies"]:

        name = "v2_{}_{}_{}".format(
            scenario["map"],
            scenario["seed"],
            policy
        )

        folder = OUT / name

        result_file = folder / "results.json"
        trace_file = folder / "live_trace.jsonl"

        print(
            "\n===== TRIAL {}/18: {} =====".format(
                len(results) + 1, name
            ),
            flush=True
        )

        if not (
            result_file.exists()
            and trace_file.exists()
        ):

            if folder.exists():

                stamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                folder.rename(
                    OUT / ("_incomplete_" + name + "_" + stamp)
                )

            env = os.environ.copy()

            env.update({
                "PAIR_ID": name,
                "PAIR_MAP": scenario["map"],
                "PAIR_WEATHER": scenario["weather"],
                "PAIR_SEED": str(scenario["seed"]),
                "PAIR_POLICY": policy
            })

            subprocess.run(
                [
                    sys.executable, "-u",
                    "Scripts/v2/vehicle_episode.py"
                ],
                cwd=str(ROOT),
                env=env,
                check=True
            )

        else:

            print("[RESUME] Existing trial preserved")

        report = json.loads(
            result_file.read_text()
        )

        rows = [
            json.loads(line)
            for line in trace_file.read_text().splitlines()
        ]

        assert len(rows) == scenario["frames"]

        assert report["policy"] == policy
        assert report["map"] == scenario["map"]
        assert report["weather"] == scenario["weather"]
        assert report["seed"] == scenario["seed"]

        for check in [
            "all_control_steps",
            "aligned_observations",
            "injected_faults_quarantined",
            "fallback_braking_verified",
            "no_callback_errors",
            "cleanup_success"
        ]:

            assert report["checks"][check], check

        for i, row in enumerate(rows):

            expected = {
                event["sensor"]
                for event in scenario["fault_events"]
                if event["start"] <= i < event["end"]
            }

            assert set(row["injected_faults"]) == expected

            if row["actual_command_mode"] in [
                "fallback", "collision_stop", "goal_stop"
            ]:

                assert row["control"]["brake"] == 1.0
                assert row["control"]["throttle"] == 0.0

        route_hashes.add(report["route_hash"])

        results.append({
            "scenario": scenario["seed"],
            "map": report["map"],
            "weather": report["weather"],
            "fault_family": report["fault_family"],
            "policy": policy,
            "route_hash": report["route_hash"],
            "route_length_m": report["route_length_m"],
            "route_progress": report["route_progress"],
            "route_completed": report["route_completed"],
            "collision_free_completion":
                report["collision_free_completion"],
            "collision_incident": report["collision_incident"],
            "collision_callbacks": report["collision_callbacks"],
            "completion_seconds": (
                report["route_completion_step"] / 10
                if report["route_completion_step"] is not None
                else ""
            ),
            "distance_m": report["distance_travelled_m"],
            "normal_frames": report["mode_counts"].get(
                "normal", 0
            ),
            "fallback_frames": report["mode_counts"].get(
                "fallback", 0
            ),
            "mean_latency_ms": report["mean_roundtrip_latency_ms"],
            "p95_latency_ms": report["p95_roundtrip_latency_ms"],
            "restorations": report["restoration_events"],
            "injected_sensor_frames":
                report["injected_sensor_fault_frames"],
            "control_steps": len(rows)
        })

        with (OUT / "trial_summary.csv").open(
            "w", newline=""
        ) as file:

            writer = csv.DictWriter(
                file, fieldnames=list(results[0])
            )

            writer.writeheader()
            writer.writerows(results)

        print("[PASS] Trial evidence verified", flush=True)

    assert len(route_hashes) == 1, (
        "Paired policies did not use identical routes"
    )

    print("[PASS] Matched route verified")

assert len(results) == 18

for path, checksum in protocol["artifact_hashes"].items():

    assert hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest() == checksum

summary = {
    "completed_trials": len(results),
    "independent_route_scenarios": 6,
    "compared_policies": 3,
    "total_control_steps": sum(
        row["control_steps"] for row in results
    ),
    "matched_routes_verified": True,
    "matched_faults_verified": True,
    "behavioral_outcomes_preserved": True,
    "frozen_artifacts_unchanged": True,
    "all_technical_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))

print("STEP 47 EXTENDED VEHICLE TRIALS COMPLETED")
