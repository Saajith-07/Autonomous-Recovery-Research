import os
import csv
import hashlib
import json
import math
import time
import random
import select
import threading
import subprocess

from collections import Counter
from datetime import datetime
from pathlib import Path

import carla
import numpy as np
from faults import corrupt, range_distance, hazard_stop

ROOT = Path.cwd()

run_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

run_id = os.environ["PAIR_ID"]

OUT = ROOT / "Results/v6_live/trials" / run_id

OUT.mkdir(parents=True, exist_ok=False)

TICKS = 600
DELAY = 3
DT = 0.1

SENSORS = ["camera", "lidar", "radar"]

records = {}
collisions = []
callback_errors = []
point_records = {}
rows = []

actors = []
sensors = []

lock = threading.Lock()

client = carla.Client(
    os.environ["WIN_HOST"],
    int(os.environ.get("CARLA_PORT", "2000"))
)

client.set_timeout(120.0)

assert client.get_server_version() == "0.9.10"

current_world = client.get_world()

assert not len(
    current_world.get_actors().filter("vehicle.*")
), "Existing vehicles detected"

world = client.load_world(os.environ["PAIR_MAP"])

client.set_timeout(30.0)

roadmap = world.get_map()
library = world.get_blueprint_library()

original_settings = world.get_settings()
original_weather = world.get_weather()

vehicle = None
worker = None

cleanup_errors = []

print("=" * 65)
print("LIVE CARLA CLOSED-LOOP RECOVERY")
print("=" * 65)

def read_worker(timeout):

    ready, _, _ = select.select(
        [worker.stdout], [], [], timeout
    )

    if not ready:

        raise RuntimeError(
            "Prediction worker response timeout"
        )

    line = worker.stdout.readline()

    if not line:

        raise RuntimeError(
            "Prediction worker exited"
        )

    response = json.loads(line)

    if response["status"] == "error":

        raise RuntimeError(response["message"])

    return response

def sensor_callback(name, measurement):

    try:

        if name == "camera":

            data = np.frombuffer(
                measurement.raw_data,
                dtype=np.uint8
            ).reshape(
                measurement.height,
                measurement.width,
                4
            )

            quality = float(
                data[:, :, :3].std()
            )

            finite = True
            forward_distance = None

        else:

            data = np.frombuffer(
                measurement.raw_data,
                dtype=np.float32
            ).reshape(-1, 4)

            quality = int(len(data))

            finite = bool(
                np.isfinite(data).all()
            )
            forward_distance = range_distance(name, data) if finite else None

        with lock:

            records.setdefault(
                measurement.frame, {}
            )[name] = {
                "received": 1,
                "raw_bytes": len(measurement.raw_data),
                "quality": quality,
                "finite": finite,
                "forward_distance_m": forward_distance
            }
            if name != "camera":
                point_records.setdefault(measurement.frame, {})[name] = data.copy()

    except Exception as exc:

        with lock:

            callback_errors.append({
                "sensor": name,
                "error": str(exc)
            })

def collision_callback(event):

    with lock:

        collisions.append({
            "frame": int(event.frame),
            "other_actor":
                event.other_actor.type_id
        })

def spawn_sensor(name, identifier, transform, settings):

    blueprint = library.find(identifier)

    for key, value in settings.items():

        blueprint.set_attribute(
            key, str(value)
        )

    sensor = world.spawn_actor(
        blueprint,
        transform,
        attach_to=vehicle
    )

    actors.append(sensor)
    sensors.append(sensor)

    sensor.listen(
        lambda data, n=name:
        sensor_callback(n, data)
    )

    print("[PASS] Spawned:", name)

def speed_ms():

    v = vehicle.get_velocity()

    return math.sqrt(
        v.x ** 2 + v.y ** 2 + v.z ** 2
    )


route_points = []
route_cursor = 0
route_goal_step = None

def build_route(spawn):

    wp = roadmap.get_waypoint(
        spawn.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )

    if wp is None:
        return None

    path = [wp]
    visited = set()

    for _ in range(40):

        candidates = wp.next(2.0)

        if not candidates:
            return None

        yaw = wp.transform.rotation.yaw

        def turn(candidate):
            delta = (
                candidate.transform.rotation.yaw - yaw + 180
            ) % 360 - 180
            return abs(delta)

        wp = min(
            candidates,
            key=lambda candidate: (
                turn(candidate),
                candidate.road_id,
                candidate.lane_id,
                candidate.s
            )
        )

        if turn(wp) > 65:
            return None

        key = (
            wp.road_id,
            wp.lane_id,
            round(wp.s, 2)
        )

        if key in visited:
            return None

        visited.add(key)
        path.append(wp)

    return [
        waypoint.transform.location
        for waypoint in path
    ]

def update_route(location, step):

    global route_cursor, route_goal_step

    while route_cursor < len(route_points):

        target = route_points[route_cursor]

        error = math.hypot(
            target.x - location.x,
            target.y - location.y
        )

        if error > 3.0:
            break

        route_cursor += 1

    if (
        route_cursor >= len(route_points)
        and route_goal_step is None
    ):
        route_goal_step = step

def command_vehicle(mode):

    if mode in ["fallback", "collision_stop", "goal_stop", "hazard_stop"]:

        control = carla.VehicleControl(
            throttle=0.0,
            steer=0.0,
            brake=1.0
        )

    else:

        target_speed = (
            5.0 if mode == "normal" else 2.5
        )

        transform = vehicle.get_transform()
        location = transform.location

        target = route_points[
            min(route_cursor + 2, len(route_points) - 1)
        ]

        yaw = math.radians(transform.rotation.yaw)

        angle = math.atan2(
            target.y - location.y,
            target.x - location.x
        ) - yaw

        error = math.atan2(
            math.sin(angle), math.cos(angle)
        )

        speed_error = target_speed - speed_ms()

        control = carla.VehicleControl(
            throttle=max(
                0.0, min(0.60, 0.20 * speed_error)
            ),
            steer=max(-0.8, min(0.8, 1.5 * error)),
            brake=max(
                0.0, min(1.0, -0.25 * speed_error)
            )
        )

    vehicle.apply_control(control)

    return {
        "throttle": float(control.throttle),
        "steer": float(control.steer),
        "brake": float(control.brake)
    }


manifest_path = (
    ROOT /
    "Results/v6_live/protocol/trial_manifest.csv"
)

with manifest_path.open() as file:

    scenario = next(
        item for item in csv.DictReader(file)
        if item["trial_id"] == run_id
    )

assert scenario["map"] == os.environ["PAIR_MAP"]
assert scenario["weather"] == os.environ["PAIR_WEATHER"]
assert int(scenario["seed"]) == int(os.environ["PAIR_SEED"])
assert scenario["policy"] == os.environ["PAIR_POLICY"]

schedule_path = ROOT / scenario["fault_schedule_path"]

assert hashlib.sha256(
    schedule_path.read_bytes()
).hexdigest() == scenario["fault_schedule_sha256"]

with schedule_path.open() as file:

    schedule = list(csv.DictReader(file))

assert len(schedule) == TICKS

assert all(
    int(row["step"]) == index
    for index, row in enumerate(schedule)
)

def injected_sensors(step):

    return [
        sensor for sensor in SENSORS
        if int(schedule[step][sensor + "_mode"]) != 0
    ]

def missing():

    return {
        "received": 0,
        "raw_bytes": 0,
        "quality": None,
        "finite": False,
        "forward_distance_m": None
    }

try:

    print("\n===== STARTING PREDICTION WORKER =====")

    research_python = Path(os.environ["V6_RESEARCH_PYTHON"])

    assert research_python.is_file()

    environment = os.environ.copy()

    for name in [
        "PYTHONPATH",
        "PYTHONHOME",
        "LD_LIBRARY_PATH",
        "CONDA_PREFIX"
    ]:

        environment.pop(name, None)

    environment["OMP_NUM_THREADS"] = "2"
    environment["MKL_NUM_THREADS"] = "2"

    worker = subprocess.Popen(
        [
            str(research_python),
            "-u",
            "Scripts/v6_live/worker.py"
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=environment
    )

    ready = read_worker(30.0)

    assert ready["status"] == "ready"

    print("[PASS] Research prediction worker connected")
    print("Policy:", ready["policy"])

    settings = world.get_settings()

    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = False

    world.apply_settings(settings)

    world.set_weather(
        getattr(carla.WeatherParameters, os.environ["PAIR_WEATHER"])
    )

    blueprint = library.find(
        "vehicle.tesla.model3"
    )

    points = roadmap.get_spawn_points()

    random.Random(int(os.environ["PAIR_SEED"])).shuffle(points)


    route_store = OUT.parent / "_routes"

    route_store.mkdir(
        parents=True,
        exist_ok=True
    )

    frozen_route_file = route_store / (
        scenario["scenario_id"] + ".json"
    )

    frozen_route = (
        json.loads(frozen_route_file.read_text())
        if frozen_route_file.exists()
        else None
    )

    forbidden = set(json.loads((ROOT / "Results/v6_live/protocol/prior_route_hashes.json").read_text()))
    for old in route_store.glob("*.json"):
        if old != frozen_route_file:
            forbidden.add(hashlib.sha256(json.dumps(json.loads(old.read_text()), sort_keys=True).encode()).hexdigest())
    for point in points:

        proposed_route = build_route(point)

        if proposed_route is None:
            continue

        route_metadata = {
            "spawn": [
                point.location.x,
                point.location.y,
                point.location.z,
                point.rotation.yaw
            ],
            "waypoints": [
                [loc.x, loc.y, loc.z]
                for loc in proposed_route
            ]
        }

        if (
            frozen_route is not None
            and route_metadata != frozen_route
        ):

            continue

        route_candidate_hash = hashlib.sha256(json.dumps(route_metadata, sort_keys=True).encode()).hexdigest()
        if frozen_route is None and route_candidate_hash in forbidden:
            continue
        vehicle = world.try_spawn_actor(
            blueprint, point
        )

        if vehicle is None:
            continue

        route_points = proposed_route

        route_hash = hashlib.sha256(
            json.dumps(
                route_metadata,
                sort_keys=True
            ).encode()
        ).hexdigest()

        if frozen_route is None:

            temporary = frozen_route_file.with_suffix(
                ".tmp"
            )

            temporary.write_text(
                json.dumps(route_metadata, indent=2)
            )

            temporary.replace(frozen_route_file)

            print("[PASS] Route geometry frozen before driving")

        else:

            print("[PASS] Frozen route geometry reproduced")

        (OUT / "route.json").write_text(
            json.dumps(route_metadata, indent=2)
        )

        break

    assert vehicle is not None
    actors.append(vehicle)
    assert len(route_points) == 41

    obstacle = None
    if int(scenario["obstacle"]):
        target = route_points[17]
        ahead = route_points[18]
        yaw = math.degrees(math.atan2(ahead.y - target.y, ahead.x - target.x))
        location = carla.Location(x=target.x, y=target.y, z=target.z + .35)
        obstacle = world.try_spawn_actor(library.find("vehicle.tesla.model3"), carla.Transform(location, carla.Rotation(yaw=yaw)))
        assert obstacle is not None, "Planned obstacle could not spawn; technical failure"
        actors.append(obstacle)
        obstacle.set_simulate_physics(False)
        print("[PASS] Matched stationary obstacle spawned")

    spawn_sensor(
        "camera",
        "sensor.camera.rgb",
        carla.Transform(
            carla.Location(x=1.5, z=1.7)
        ),
        {
            "image_size_x": 400,
            "image_size_y": 300,
            "fov": 90,
            "sensor_tick": 0.0
        }
    )

    spawn_sensor(
        "lidar",
        "sensor.lidar.ray_cast",
        carla.Transform(
            carla.Location(z=2.5)
        ),
        {
            "channels": 16,
            "range": 50,
            "points_per_second": 32000,
            "rotation_frequency": 10,
            "sensor_tick": 0.0
        }
    )

    spawn_sensor(
        "radar",
        "sensor.other.radar",
        carla.Transform(
            carla.Location(x=2.0, z=1.0)
        ),
        {
            "horizontal_fov": 30,
            "vertical_fov": 30,
            "range": 50,
            "points_per_second": 1500,
            "sensor_tick": 0.0
        }
    )

    collision_sensor = world.spawn_actor(
        library.find("sensor.other.collision"),
        carla.Transform(),
        attach_to=vehicle
    )

    actors.append(collision_sensor)
    sensors.append(collision_sensor)

    collision_sensor.listen(collision_callback)

    vehicle.apply_control(
        carla.VehicleControl(brake=1.0)
    )

    for _ in range(10):

        world.tick()

    frames = []

    start_position = vehicle.get_location()
    previous_position = start_position

    distance = 0.0

    print("\n===== LIVE CLOSED-LOOP EXECUTION =====")

    with (OUT / "live_trace.jsonl").open("w") as trace:

        for tick in range(TICKS + DELAY):

            frame = world.tick()

            location = vehicle.get_location()

            distance += math.hypot(
                location.x - previous_position.x,
                location.y - previous_position.y
            )

            previous_position = location

            frames.append({
                "frame": int(frame),
                "speed_kmh": speed_ms() * 3.6
            })

            if tick < DELAY:
                continue

            step = tick - DELAY

            source_frame = frames[step]

            deadline = time.monotonic() + 0.5

            while time.monotonic() < deadline:

                with lock:

                    available = all(
                        name in records.get(
                            source_frame["frame"], {}
                        )
                        for name in SENSORS
                    )

                if available:
                    break

                time.sleep(0.005)

            with lock:

                observed = records.pop(source_frame["frame"], {}).copy()
                points_at_frame = point_records.pop(source_frame["frame"], {})
                # Free old callback data; current and delayed frames remain available.
                for old in list(point_records):
                    if old < source_frame["frame"]: point_records.pop(old, None)
                for old in list(records):
                    if old < source_frame["frame"]: records.pop(old, None)

            telemetry = {
                name: observed.get(
                    name, missing()
                )
                for name in SENSORS
            }

            natural_missing = [
                name for name in SENSORS
                if not telemetry[name]["received"]
            ]

            raw_observations = {
                name: dict(value)
                for name, value in telemetry.items()
            }

            injected = injected_sensors(step)

            for j, name in enumerate(SENSORS):
                mode_id = int(schedule[step][name + "_mode"])
                severity = float(schedule[step][name + "_severity"])
                telemetry[name] = corrupt(name, telemetry[name], points_at_frame.get(name, np.empty((0,4), np.float32)), mode_id, severity, int(scenario["fault_seed"]) * 10000 + step * 3 + j)

            request = {
                "step": step,
                "speed_kmh": source_frame["speed_kmh"],
                "sensors": telemetry
            }

            started = time.perf_counter()

            worker.stdin.write(
                json.dumps(request) + "\n"
            )

            worker.stdin.flush()

            response = read_worker(2.0)

            roundtrip_ms = (
                time.perf_counter() - started
            ) * 1000

            assert response["status"] == "ok"
            assert response["step"] == step

            assert not any(f and not q for f,q in zip(response["observed_faults"], response["quarantined"]))
            if obstacle is not None and step >= int(scenario["obstacle_clear_step"]):
                assert obstacle.destroy()
                actors.remove(obstacle)
                obstacle = None

            update_route(location, step)

            mode = response["mode"]
            if mode != "fallback" and hazard_stop(telemetry, response["quarantined"], source_frame["speed_kmh"] / 3.6):
                mode = "hazard_stop"

            if route_goal_step is not None:
                mode = "goal_stop"

            with lock:

                if collisions:

                    mode = "collision_stop"

            control = command_vehicle(mode)

            row = {
                "step": step,
                "source_frame": source_frame["frame"],
                "control_frame": int(frame),
                "observation_delay_frames":
                    int(frame) - source_frame["frame"],
                "injected_faults": injected,
                "fault_modes": [int(schedule[step][s + "_mode"]) for s in SENSORS],
                "obstacle_present": obstacle is not None,
                "natural_missing": natural_missing,
                "observations": telemetry,
                "source_speed_kmh": source_frame["speed_kmh"],
                "raw_observations": raw_observations,
                "route_progress": (
                    route_cursor / len(route_points)
                ),
                "route_completed": (
                    route_goal_step is not None
                ),
                "response": response,
                "actual_command_mode": mode,
                "control": control,
                "speed_kmh": speed_ms() * 3.6,
                "distance_m": distance,
                "roundtrip_latency_ms": roundtrip_ms
            }

            rows.append(row)

            trace.write(
                json.dumps(row) + "\n"
            )

            trace.flush()

            if (step + 1) % 20 == 0:

                print(
                    "Frame:", step + 1, "/", TICKS,
                    "| Mode:", mode,
                    "| Speed:",
                    round(row["speed_kmh"], 2),
                    "| Risk:",
                    response["risk"],
                    flush=True
                )

    vehicle.apply_control(
        carla.VehicleControl(brake=1.0)
    )

    for _ in range(5):

        world.tick()

except Exception:

    if vehicle is not None:

        try:

            vehicle.apply_control(
                carla.VehicleControl(brake=1.0)
            )

            world.tick()

            print("[PASS] Emergency braking requested")

        except Exception:
            pass

    raise

finally:

    print("\n===== CLEANUP =====")

    if worker is not None:

        try:

            worker.stdin.write(
                '{"command":"shutdown"}\n'
            )

            worker.stdin.flush()
            worker.wait(timeout=5)

        except Exception:

            worker.terminate()

            try:

                worker.wait(timeout=5)

            except subprocess.TimeoutExpired:

                worker.kill()
                worker.wait()

    for sensor in sensors:

        try:
            sensor.stop()

        except Exception as exc:
            cleanup_errors.append(str(exc))

    for actor in reversed(actors):

        try:
            actor.destroy()

        except Exception as exc:
            cleanup_errors.append(str(exc))

    try:
        world.set_weather(original_weather)

    except Exception as exc:
        cleanup_errors.append(str(exc))

    try:
        world.apply_settings(original_settings)

    except Exception as exc:
        cleanup_errors.append(str(exc))

    print("Cleanup errors:", cleanup_errors)

print("\n===== CLOSED-LOOP RESULTS =====")

modes = Counter(
    row["actual_command_mode"]
    for row in rows
)

latencies = np.array([
    row["roundtrip_latency_ms"]
    for row in rows
])

summary = {
    "run_id": run_id,
    "policy": os.environ["PAIR_POLICY"],
    "map": os.environ["PAIR_MAP"],
    "weather": os.environ["PAIR_WEATHER"],
    "seed": int(os.environ["PAIR_SEED"]),
    "recorded_control_steps": len(rows),
    "mode_counts": dict(modes),
    "distance_travelled_m":
        float(rows[-1]["distance_m"]),
    "maximum_speed_kmh": max(
        row["speed_kmh"] for row in rows
    ),
    "restoration_events": sum(
        sum(row["response"]["restored"])
        for row in rows
    ),
    "injected_sensor_fault_frames": sum(
        len(row["injected_faults"])
        for row in rows
    ),
    "natural_missing_observations": sum(
        len(row["natural_missing"])
        for row in rows
    ),
    "mean_roundtrip_latency_ms":
        float(latencies.mean()),
    "p95_roundtrip_latency_ms":
        float(np.percentile(latencies, 95)),
    "max_roundtrip_latency_ms":
        float(latencies.max()),
    "observation_delay_frames": DELAY,
    "collision_callbacks": len(collisions),
    "collision_incident": bool(collisions),
    "route_hash": route_hash,
    "route_completed": route_goal_step is not None,
    "collision_free_completion": (
        route_goal_step is not None and not collisions
    ),
    "route_completion_step": route_goal_step,
    "route_progress": route_cursor / len(route_points),
    "route_length_m": sum(
        route_points[i].distance(route_points[i-1])
        for i in range(1, len(route_points))
    ),
    "fault_family": scenario["fault_family"],
    "scenario_id": scenario["scenario_id"],
    "fault_schedule_sha256": scenario["fault_schedule_sha256"],
    "callback_errors": callback_errors,
    "cleanup_errors": cleanup_errors
}

checks = {
    "observable_faults_quarantined": all(not f or q for row in rows for f,q in zip(row["response"]["observed_faults"],row["response"]["quarantined"])),
    "all_control_steps": len(rows) == TICKS,
    "normal_operation_exercised":
        modes["normal"] > 0,
    "restricted_operation_exercised":
        modes["degraded"] + modes["fallback"] > 0,
    "fallback_exercised":
        modes["fallback"] > 0,
    "fallback_braking_verified": all(
        row["control"]["brake"] == 1.0
        and row["control"]["throttle"] == 0.0
        for row in rows
        if row["actual_command_mode"] == "fallback"
    ),
    "injected_faults_quarantined": all(
        row["response"]["quarantined"][
            SENSORS.index(name)
        ]
        for row in rows
        for name in row["injected_faults"]
    ),
    "aligned_observations": all(
        row["observation_delay_frames"] == DELAY
        for row in rows
    ),
    "vehicle_moved":
        summary["distance_travelled_m"] > 5,
    "no_callback_errors":
        len(callback_errors) == 0,
    "cleanup_success":
        len(cleanup_errors) == 0
}

summary["checks"] = checks
summary["all_passed"] = all(checks.values())

with (OUT / "results.json").open("w") as file:

    json.dump(summary, file, indent=4)

print(json.dumps(summary, indent=4))

if not summary["all_passed"]:

    print(
        "Some behavioural checks failed;",
        "outcome preserved for comparative evaluation"
    )

print("\nPAIRED CARLA TRIAL FINISHED")
