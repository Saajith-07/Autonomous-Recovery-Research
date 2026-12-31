import os
import sys
import csv
import json
import shutil
import subprocess

from datetime import datetime
from pathlib import Path

ROOT = Path("Results/paired_closed_loop")

ROOT.mkdir(parents=True, exist_ok=True)

scenarios = [
    ("Town03", "ClearNoon", 47),
    ("Town04", "HardRainSunset", 48)
]

policies = [
    "reactive",
    "fixed_05_seconds",
    "tuned_fixed_recovery",
    "short_history_predictive",
    "proposed_risk_aware"
]

results = []

print("=" * 65)
print("PAIRED LIVE CARLA EXPERIMENTS")
print("=" * 65)

for town, weather, seed in scenarios:

    for policy in policies:

        run_id = "{}_{}_{}_{}".format(
            town, weather, seed, policy
        )

        folder = ROOT / run_id

        report = folder / "results.json"

        trace = folder / "live_trace.jsonl"

        print("\n===== TRIAL:", run_id, "=====", flush=True)

        if not (
            report.is_file()
            and trace.is_file()
        ):

            if folder.exists():

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                shutil.move(
                    str(folder),
                    str(ROOT / (
                        "_incomplete_" + run_id + timestamp
                    ))
                )

            environment = os.environ.copy()

            environment.update({
                "PAIR_ID": run_id,
                "PAIR_MAP": town,
                "PAIR_WEATHER": weather,
                "PAIR_SEED": str(seed),
                "PAIR_POLICY": policy
            })

            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "Scripts/run_paired_episode.py"
                ],
                env=environment,
                check=True
            )

        else:

            print("[SKIP] Previously recorded trial")

        with report.open() as file:

            result = json.load(file)

        with trace.open() as file:

            rows = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        assert len(rows) == 320

        assert result["policy"] == policy
        assert result["map"] == town
        assert result["weather"] == weather
        assert result["seed"] == seed

        for check in [
            "all_control_steps",
            "aligned_observations",
            "injected_faults_quarantined",
            "fallback_braking_verified",
            "no_callback_errors",
            "cleanup_success"
        ]:

            assert result["checks"][check], check

        evaluated = 0
        premature = 0

        sensor_names = [
            "camera", "lidar", "radar"
        ]

        for t, row in enumerate(rows[:-20]):

            for s, restored in enumerate(
                row["response"]["restored"]
            ):

                if not restored:
                    continue

                evaluated += 1

                sensor = sensor_names[s]

                current_fault = (
                    sensor in row["injected_faults"]
                )

                future_onset = any(
                    sensor in rows[k]["injected_faults"]
                    and sensor not in
                        rows[k-1]["injected_faults"]
                    for k in range(t+1, t+21)
                )

                premature += int(
                    current_fault or future_onset
                )

        modes = result["mode_counts"]

        results.append({
            "map": town,
            "weather": weather,
            "seed": seed,
            "policy": policy,
            "control_steps": len(rows),
            "distance_m": result["distance_travelled_m"],
            "collision_callbacks":
                result["collision_callbacks"],
            "normal_frames": modes.get("normal", 0),
            "degraded_frames": modes.get("degraded", 0),
            "fallback_frames": modes.get("fallback", 0),
            "collision_stop_frames":
                modes.get("collision_stop", 0),
            "restorations": result["restoration_events"],
            "evaluable_restorations": evaluated,
            "premature_restorations": premature,
            "premature_restoration_rate":
                premature / evaluated
                if evaluated else "",
            "mode_switches": sum(
                rows[i]["actual_command_mode"]
                != rows[i-1]["actual_command_mode"]
                for i in range(1, len(rows))
            ),
            "natural_missing_observations":
                result["natural_missing_observations"],
            "mean_latency_ms":
                result["mean_roundtrip_latency_ms"],
            "p95_latency_ms":
                result["p95_roundtrip_latency_ms"]
        })

        with (
            ROOT / "paired_trial_summary.csv"
        ).open("w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(results[0].keys())
            )

            writer.writeheader()
            writer.writerows(results)

        print("[PASS] Trial evidence recorded")

assert len(results) == 10

print("\n===== PAIRED CARLA RESULTS =====")

for result in results:

    print(
        result["map"],
        "|", result["policy"],
        "| Distance:", round(result["distance_m"], 2),
        "| Collision callbacks:",
        result["collision_callbacks"],
        "| Premature restorations:",
        result["premature_restorations"]
    )

print("\nALL 10 PAIRED CARLA TRIALS COMPLETED")
