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

OUT = ROOT / "Results/v5_extension/reference_vehicle_trials"

PROTOCOL = ROOT / "Results/v5_extension/reference_live_protocol"

SENSORS = ["camera", "lidar", "radar"]

TICKS = 600

HORIZON = 20

parser = argparse.ArgumentParser()

parser.add_argument(
    "--max-new-trials",
    type=int,
    default=None
)


parser.add_argument(
    "--phase",
    choices=["pilot", "final"],
    required=True
)

args = parser.parse_args()

PLANNED_TRIALS = (
    3 if args.phase == "pilot" else 168
)

PLANNED_ROUTES = (
    1 if args.phase == "pilot" else 56
)

STEP = 117

PREFIX = (
    "pilot_" if args.phase == "pilot" else ""
)

if args.phase == "final":

    pilot = json.loads(
        (OUT / "pilot_verification.json").read_text()
    )

    assert pilot["all_technical_checks_passed"]
    assert pilot["completed_trials"] == 3


assert args.max_new_trials is None or args.max_new_trials > 0

OUT.mkdir(parents=True, exist_ok=True)

lock = (OUT / ".runner.lock").open("w")

try:

    fcntl.flock(
        lock,
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )

except BlockingIOError:

    sys.exit("Another independent trial runner is active.")


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def atomic_json(path, payload):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(payload, indent=2)
    )

    temporary.replace(path)


def verify_frozen():

    frozen = json.loads(
        (PROTOCOL / "frozen_protocol.json").read_text()
    )

    for path, expected in frozen["protected_hashes"].items():

        assert digest(ROOT / path) == expected, path

    live_freeze = OUT / "live_artifacts.json"


    files = [
        "Scripts/v5_extension/run_reference_live_trials.py",
        "Configs/v5_extension/reference_live_evaluation_protocol.json",
        "Scripts/v5_extension/reference_vehicle_episode.py",
        "Scripts/v5/vehicle_recovery_worker.py",
        "Scripts/v5/streaming_hazard.py",
        "Scripts/v5_extension/reference_worker.py",
        "Scripts/v5_extension/dynamic_simplex_reference.py",
        "Configs/v5_extension/frozen_reference_policy.json",
        "Results/v5_extension/reference_live_protocol/frozen_protocol.json"
    ]

    if not live_freeze.exists():

        atomic_json(
            live_freeze,
            {
                path: digest(ROOT / path)
                for path in files
            }
        )

    previous = json.loads(
        live_freeze.read_text()
    )

    for path, expected in previous.items():

        assert digest(ROOT / path) == expected, path

    print("[PASS] Frozen experimental artifacts verified")


verify_frozen()

with (PROTOCOL / (args.phase + "_trial_manifest.csv")).open() as file:

    trials = list(csv.DictReader(file))

assert len(trials) == PLANNED_TRIALS

assert len({
    row["scenario_id"]
    for row in trials
}) == PLANNED_ROUTES

incomplete = OUT / "_incomplete"

interrupted = OUT / "_interrupted"

incomplete.mkdir(exist_ok=True)

interrupted.mkdir(exist_ok=True)


def archive_failure(trial_id, reason, destination):

    folder = OUT / trial_id

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    target = destination / (
        trial_id + "__" + stamp
    )

    if folder.exists():

        folder.rename(target)

    else:

        target.mkdir()

    atomic_json(
        target / "failure.json",
        {
            "trial_id": trial_id,
            "reason": str(reason),
            "recorded_at": stamp
        }
    )

    print("[PRESERVED]", target, flush=True)


def verify_trial(entry):

    folder = OUT / entry["trial_id"]

    report = json.loads(
        (folder / "results.json").read_text()
    )

    rows = [
        json.loads(line)
        for line in (
            folder / "live_trace.jsonl"
        ).read_text().splitlines()
    ]

    assert len(rows) == TICKS

    assert report["policy"] == entry["policy"]
    assert report["map"] == entry["map"]
    assert report["weather"] == entry["weather"]
    assert report["seed"] == int(entry["seed"])

    assert (
        report["fault_schedule_sha256"]
        == entry["fault_schedule_sha256"]
    )

    for name in [
        "all_control_steps",
        "aligned_observations",
        "injected_faults_quarantined",
        "fallback_braking_verified",
        "no_callback_errors",
        "cleanup_success"
    ]:

        assert report["checks"][name], name

    frozen_route = json.loads(
        (
            OUT / "_routes" /
            (entry["scenario_id"] + ".json")
        ).read_text()
    )

    actual_route = json.loads(
        (folder / "route.json").read_text()
    )

    assert actual_route == frozen_route

    route_hash = hashlib.sha256(
        json.dumps(
            actual_route,
            sort_keys=True
        ).encode()
    ).hexdigest()

    assert report["route_hash"] == route_hash

    schedule_path = ROOT / entry["fault_schedule_path"]

    assert (
        digest(schedule_path)
        == entry["fault_schedule_sha256"]
    )

    with schedule_path.open() as file:

        schedule = list(csv.DictReader(file))

    faults = []

    restorations = 0
    premature = 0
    withheld = 0
    unsafe = 0
    observable_unsafe = 0
    normal = 0
    fallback = 0

    for index, row in enumerate(rows):

        assert row["step"] == index

        expected = {
            sensor for sensor in SENSORS
            if int(schedule[index][sensor])
        }

        assert set(row["injected_faults"]) == expected

        faults.append(expected)

        response = row["response"]

        assert len(
            response["normalized_observation"]
        ) == 3

        assert len(response["raw_risk"]) == 3

        if entry["policy"] == "dynamic_simplex_reference":

            assert response["risk_scope"] == (
                "next_frame_observable_fault_probability"
            )

        normal += int(
            response["mode"] == "normal"
        )

        fallback += int(
            response["mode"] == "fallback"
        )

        for sensor_index, sensor in enumerate(SENSORS):

            quarantine = response[
                "quarantined"
            ][sensor_index]

            observed_fault = response[
                "observed_faults"
            ][sensor_index]

            observable_unsafe += int(
                observed_fault and not quarantine
            )

            unsafe += int(
                sensor in expected
                and not quarantine
            )

            withheld += int(
                quarantine
                and not observed_fault
            )

        if row["actual_command_mode"] in [
            "fallback",
            "collision_stop",
            "goal_stop"
        ]:

            assert row["control"]["brake"] == 1.0

            assert row["control"]["throttle"] == 0.0

    assert unsafe == 0

    for index in range(TICKS - HORIZON):

        restored = rows[index]["response"]["restored"]

        for sensor_index, sensor in enumerate(SENSORS):

            if not restored[sensor_index]:
                continue

            restorations += 1

            recurrent = sensor in faults[index]

            for future in range(
                index + 1,
                index + HORIZON + 1
            ):

                if (
                    sensor in faults[future]
                    and sensor not in faults[future - 1]
                ):

                    recurrent = True

            premature += int(recurrent)

    return {
        "trial_id": entry["trial_id"],
        "scenario_id": entry["scenario_id"],
        "scenario": int(entry["seed"]),
        "map": entry["map"],
        "weather": entry["weather"],
        "fault_family": entry["fault_family"],
        "policy": entry["policy"],
        "route_hash": route_hash,
        "route_length_m": report["route_length_m"],
        "route_progress": report["route_progress"],
        "route_completed": report["route_completed"],
        "collision_free_completion":
            report["collision_free_completion"],
        "collision_incident":
            report["collision_incident"],
        "distance_m": report["distance_travelled_m"],
        "normal_rate": normal / TICKS,
        "fallback_rate": fallback / TICKS,
        "goal_stop_frames":
            report["mode_counts"].get("goal_stop", 0),
        "collision_stop_frames":
            report["mode_counts"].get("collision_stop", 0),
        "unsafe_injected_frames": unsafe,
        "observable_faulty_sensors_trusted":
            observable_unsafe,
        "observably_healthy_withheld_frames": withheld,
        "evaluable_restorations": restorations,
        "premature_restorations": premature,
        "premature_restoration_rate":
            premature / restorations
            if restorations else "",
        "mean_latency_ms":
            report["mean_roundtrip_latency_ms"],
        "p95_latency_ms":
            report["p95_roundtrip_latency_ms"],
        "injected_sensor_frames":
            report["injected_sensor_fault_frames"],
        "control_steps": len(rows),
        "trace_sha256":
            digest(folder / "live_trace.jsonl"),
        "results_sha256":
            digest(folder / "results.json")
    }


results = []

new_trials = 0

started = time.perf_counter()


def save_progress():

    if results:

        temporary = OUT / (PREFIX + "trial_summary.tmp")

        with temporary.open(
            "w", newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(results[0])
            )

            writer.writeheader()

            writer.writerows(results)

        temporary.replace(
            OUT / (PREFIX + "trial_summary.csv")
        )

    counts = {}

    for row in results:

        scenario = row["scenario_id"]

        counts[scenario] = (
            counts.get(scenario, 0) + 1
        )

    completed_routes = sum(
        count == 3
        for count in counts.values()
    )

    progress = {
        "completed_trials": len(results),
        "planned_trials": PLANNED_TRIALS,
        "completed_matched_routes": completed_routes,
        "planned_routes": PLANNED_ROUTES,
        "remaining_trials": PLANNED_TRIALS - len(results),
        "technical_failure_attempts":
            sum(
                len(list(incomplete.glob(
                    entry["trial_id"] + "__*"
                )))
                for entry in trials
            ),
        "interrupted_attempts":
            sum(
                len(list(interrupted.glob(
                    entry["trial_id"] + "__*"
                )))
                for entry in trials
            ),
        "total_control_steps": sum(
            row["control_steps"]
            for row in results
        ),
        "completed_percent":
            100 * len(results) / PLANNED_TRIALS
    }

    atomic_json(
        OUT / (PREFIX + "progress.json"),
        progress
    )


for index, entry in enumerate(trials, 1):

    trial_id = entry["trial_id"]

    folder = OUT / trial_id

    print(
        "\n===== TRIAL {}/{}: {} =====".format(
            index, PLANNED_TRIALS, trial_id
        ),
        flush=True
    )

    if folder.exists():

        try:

            result = verify_trial(entry)

        except Exception as exc:

            archive_failure(
                trial_id,
                "Existing incomplete evidence: " + str(exc),
                incomplete
            )

        else:

            results.append(result)

            save_progress()

            print("[RESUME] Verified trial preserved")

            continue

    if (
        args.max_new_trials is not None
        and new_trials >= args.max_new_trials
    ):

        print("[PAUSE] Requested batch completed")

        break

    previous_attempts = len(
        list(
            incomplete.glob(trial_id + "__*")
        )
    )

    success = False

    for attempt in range(previous_attempts, 3):

        env = os.environ.copy()

        env.update({
            "PAIR_ID": trial_id,
            "PAIR_MAP": entry["map"],
            "PAIR_WEATHER": entry["weather"],
            "PAIR_SEED": entry["seed"],
            "PAIR_POLICY": entry["policy"]
        })

        try:

            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "Scripts/v5_extension/reference_vehicle_episode.py"
                ],
                cwd=str(ROOT),
                env=env,
                check=True
            )

            result = verify_trial(entry)

        except KeyboardInterrupt:

            archive_failure(
                trial_id,
                "User interruption",
                interrupted
            )

            save_progress()

            print("[PAUSE] Resume with the same runner")

            sys.exit(130)

        except Exception as exc:

            archive_failure(
                trial_id,
                exc,
                incomplete
            )

            save_progress()

            print(
                "Technical attempt failed:",
                attempt + 1,
                "/ 3",
                flush=True
            )

            time.sleep(3)

        else:

            results.append(result)

            new_trials += 1

            save_progress()

            success = True

            print(
                "[PASS] Trial evidence verified",
                flush=True
            )

            print(
                "Progress:",
                len(results), "/", PLANNED_TRIALS,
                flush=True
            )

            break

    if not success:

        print(
            "Unresolved technical failure.",
            "All evidence preserved."
        )

        sys.exit(1)


print("\n===== MATCHED ROUTE VERIFICATION =====")

route_groups = {}

for row in results:

    group = route_groups.setdefault(
        row["scenario_id"],
        []
    )

    group.append(row)

for scenario, rows in route_groups.items():

    assert len({
        row["route_hash"]
        for row in rows
    }) == 1

    assert len({
        row["policy"]
        for row in rows
    }) == len(rows)

verify_frozen()

save_progress()

print(
    (OUT / (PREFIX + "progress.json")).read_text()
)

if len(results) == PLANNED_TRIALS:

    assert len(route_groups) == PLANNED_ROUTES

    assert all(
        len(rows) == 3
        for rows in route_groups.values()
    )

    expected_policies = {
        "short_history_predictive",
        "proposed_v4",
        "dynamic_simplex_reference"
    }

    for group in route_groups.values():

        assert {
            row["policy"] for row in group
        } == expected_policies

    verification = {
        "completed_implementation_step": STEP,
        "completed_trials": PLANNED_TRIALS,
        "independent_route_scenarios": PLANNED_ROUTES,
        
        "compared_policies": 3,
        "reference_is_exact_original_system": False,
        "original_dynamic_simplex_reproduced": False,
        "optimized_v5_recovery_included": False,
        "observable_faulty_sensors_trusted": sum(
            row["observable_faulty_sensors_trusted"]
            for row in results
        ),
        "reference_live_trials_completed": sum(
            row["policy"] == "dynamic_simplex_reference"
            for row in results
        ),
        "statistical_superiority_assessed": False,
        "real_world_safety_certified": False,
        "experimental_phase": args.phase,
        "unique_route_geometries": len({
            (row["map"], row["route_hash"])
            for row in results
        }),
        "pilot_excluded_from_final_results": True,

        "total_control_steps": PLANNED_TRIALS * TICKS,
        "matched_routes_verified": True,
        "matched_faults_verified": True,
        "behavioral_outcomes_preserved": True,
        "frozen_artifacts_unchanged": True,
        "test_based_model_selection": False,
        "all_technical_checks_passed": True
    }

    atomic_json(
        OUT / (PREFIX + "verification.json"),
        verification
    )

    print(json.dumps(verification, indent=2))

    print("STEP {} COMPLETED SUCCESSFULLY".format(STEP))

else:

    print(
        "STEP {} PARTIAL BATCH VERIFIED.".format(STEP),
        "Remaining independent trials are pending."
    )

print(
    "Current runner duration in seconds:",
    round(time.perf_counter() - started, 2)
)
