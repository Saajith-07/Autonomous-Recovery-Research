import os
import csv
import json
import math
import time
import random
import threading
from datetime import datetime
from pathlib import Path

import carla
import numpy as np

ROOT = Path.cwd()
SEED = int(os.environ["TEST_SEED"])
DT = 0.1
TICKS = 1200
TARGET_SPEED = 5.0

run_id = os.environ["TEST_ID"]
output = ROOT / "Datasets/raw/v5/final_independent_prediction" / run_id
output.mkdir(parents=True, exist_ok=False)

client = carla.Client(
    os.environ["WIN_HOST"],
    int(os.environ.get("CARLA_PORT", "2000"))
)
client.set_timeout(90.0)

assert client.get_client_version() == "0.9.10"
assert client.get_server_version() == "0.9.10"


existing_world = client.get_world()

if (
    len(existing_world.get_actors().filter("vehicle.*"))
    or len(existing_world.get_actors().filter("sensor.*"))
):
    raise RuntimeError(
        "Use a dedicated CARLA instance with no active test actors."
    )

world = client.load_world(os.environ["TEST_MAP"])

roadmap = world.get_map()
library = world.get_blueprint_library()

original_settings = world.get_settings()
original_weather = world.get_weather()

actors = []
sensors = []
records = {}
errors = []
collisions = []
trajectory = []

lock = threading.Lock()

print("=" * 65)
print("MIXED-MOTION INDEPENDENT SENSOR COLLECTION")
print("=" * 65)
print("Map:", roadmap.name)
print("Output:", output)

def speed_ms(vehicle):
    velocity = vehicle.get_velocity()
    return math.sqrt(
        velocity.x ** 2 +
        velocity.y ** 2 +
        velocity.z ** 2
    )

def sensor_callback(name, measurement):
    try:
        result = {
            "timestamp": float(measurement.timestamp),
            "raw_bytes": len(measurement.raw_data)
        }

        if name == "camera":
            data = np.frombuffer(
                measurement.raw_data,
                dtype=np.uint8
            ).reshape(
                measurement.height,
                measurement.width,
                4
            )

            pixels = data[:, :, :3]

            result["quality"] = float(pixels.std())
            result["mean"] = float(pixels.mean())
            result["finite"] = True

        else:
            data = np.frombuffer(
                measurement.raw_data,
                dtype=np.float32
            ).reshape(-1, 4)

            result["quality"] = int(len(data))
            result["mean"] = None
            result["finite"] = bool(
                np.isfinite(data).all()
            )

        with lock:
            records.setdefault(
                measurement.frame, {}
            )[name] = result

    except Exception as exc:
        with lock:
            errors.append({
                "sensor": name,
                "error": str(exc)
            })

def collision_callback(event):
    with lock:
        collisions.append({
            "frame": int(event.frame),
            "other_actor": event.other_actor.type_id
        })

def spawn_sensor(name, blueprint_id, transform, attributes):
    blueprint = library.find(blueprint_id)

    for key, value in attributes.items():
        if not blueprint.has_attribute(key):
            raise RuntimeError(
                "Missing sensor attribute: " + key
            )
        blueprint.set_attribute(key, str(value))

    sensor = world.spawn_actor(
        blueprint,
        transform,
        attach_to=vehicle
    )

    actors.append(sensor)
    sensors.append(sensor)

    sensor.listen(
        lambda data, n=name: sensor_callback(n, data)
    )

    print("[PASS] Sensor spawned:", name, sensor.id)

def drive_vehicle(vehicle):
    transform = vehicle.get_transform()
    location = transform.location

    waypoint = roadmap.get_waypoint(
        location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )

    if waypoint is None:
        raise RuntimeError("No driving waypoint found")

    candidates = waypoint.next(7.0)

    if not candidates:
        vehicle.apply_control(
            carla.VehicleControl(brake=1.0)
        )
        return

    yaw = math.radians(transform.rotation.yaw)

    def angle_error(candidate):
        target = candidate.transform.location

        target_angle = math.atan2(
            target.y - location.y,
            target.x - location.x
        )

        difference = target_angle - yaw

        return math.atan2(
            math.sin(difference),
            math.cos(difference)
        )

    target = min(
        candidates,
        key=lambda candidate: abs(angle_error(candidate))
    )

    error = angle_error(target)
    steering = max(-0.8, min(0.8, 1.5 * error))

    speed_error = TARGET_SPEED - speed_ms(vehicle)

    throttle = max(
        0.0,
        min(0.60, 0.20 * speed_error)
    )

    brake = max(
        0.0,
        min(1.0, -0.25 * speed_error)
    )

    vehicle.apply_control(
        carla.VehicleControl(
            throttle=throttle,
            steer=steering,
            brake=brake
        )
    )

try:
    if len(world.get_actors().filter("vehicle.*")):
        raise RuntimeError(
            "Existing vehicles detected. "
            "Use a dedicated, empty CARLA test world."
        )

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = False

    world.apply_settings(settings)
    
    world.set_weather(
        getattr(
            carla.WeatherParameters,
            os.environ["TEST_WEATHER"]
        )
    )


    print("[PASS] Synchronous mode configured")
    print("[PASS] Weather:", os.environ["TEST_WEATHER"])

    blueprint = library.find("vehicle.tesla.model3")

    spawn_points = roadmap.get_spawn_points()
    random.Random(SEED).shuffle(spawn_points)

    vehicle = None

    for spawn_point in spawn_points:
        vehicle = world.try_spawn_actor(
            blueprint,
            spawn_point
        )

        if vehicle is not None:
            break

    if vehicle is None:
        raise RuntimeError("Vehicle spawning failed")

    actors.append(vehicle)

    print("[PASS] Vehicle spawned:", vehicle.id)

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

    print("[PASS] Collision monitoring enabled")

    print("\n===== SENSOR WARMUP =====")

    vehicle.apply_control(
        carla.VehicleControl(brake=1.0)
    )

    for _ in range(10):
        world.tick()

    print("[PASS] Warmup completed")

    print("\n===== MIXED-MOTION DATA COLLECTION =====")

    for step in range(TICKS):

        commanded_stop = (step % 300) >= 180

        if commanded_stop:

            vehicle.apply_control(
                carla.VehicleControl(
                    throttle=0.0,
                    steer=0.0,
                    brake=1.0
                )
            )

        else:

            drive_vehicle(vehicle)

        frame = world.tick()
        snapshot = world.get_snapshot()

        transform = vehicle.get_transform()
        location = transform.location

        control = vehicle.get_control()

        trajectory.append({
            "step": step,
            "commanded_stop": int(commanded_stop),
            "frame": int(frame),
            "simulation_time":
                snapshot.timestamp.elapsed_seconds,
            "elapsed_seconds": round(step * DT, 3),
            "x": float(location.x),
            "y": float(location.y),
            "z": float(location.z),
            "yaw": float(transform.rotation.yaw),
            "speed_kmh": speed_ms(vehicle) * 3.6,
            "throttle": float(control.throttle),
            "steer": float(control.steer),
            "brake": float(control.brake)
        })

        if (step + 1) % 20 == 0:
            print(
                "Frames:", step + 1,
                "/", TICKS,
                "| Speed:",
                round(speed_ms(vehicle) * 3.6, 2),
                "km/h",
                flush=True
            )

    print("\n===== DRAINING SENSOR CALLBACKS =====")

    vehicle.apply_control(
        carla.VehicleControl(brake=1.0)
    )

    for _ in range(5):
        world.tick()

    expected_frames = {
        item["frame"] for item in trajectory
    }

    deadline = time.monotonic() + 10

    while time.monotonic() < deadline:

        with lock:
            complete = sum(
                all(
                    sensor in records.get(frame, {})
                    for sensor in ["camera", "lidar", "radar"]
                )
                for frame in expected_frames
            )

        if complete == TICKS:
            break

        time.sleep(0.1)

finally:
    print("\n===== CLEANUP =====")

    cleanup_errors = []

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

    if cleanup_errors:
        print("Cleanup errors:", cleanup_errors)
    else:
        print("[PASS] Temporary actors removed")
        print("[PASS] Original world settings restored")

print("\n===== EXPORTING DATASET =====")

rows = []
counts = {
    "camera": 0,
    "lidar": 0,
    "radar": 0
}

valid_counts = dict(counts)
common_frames = 0

for item in trajectory:

    row = dict(item)
    row["episode_id"] = run_id
    row["map"] = roadmap.name
    row["weather"] = os.environ["TEST_WEATHER"]
    row["seed"] = SEED
    row["injected_fault"] = 0

    frame_records = records.get(item["frame"], {})

    if all(
        name in frame_records
        for name in counts
    ):
        common_frames += 1

    for name in counts:

        sensor_data = frame_records.get(name)

        row[name + "_received"] = int(
            sensor_data is not None
        )

        if sensor_data is not None:

            counts[name] += 1

            valid = (
                sensor_data["finite"]
                and (
                    name == "radar"
                    or sensor_data["quality"] > 0
                )
            )

            valid_counts[name] += int(valid)

            row[name + "_timestamp"] = (
                sensor_data["timestamp"]
            )

            row[name + "_raw_bytes"] = (
                sensor_data["raw_bytes"]
            )

            row[name + "_quality"] = (
                sensor_data["quality"]
            )

            row[name + "_mean"] = (
                sensor_data["mean"]
            )

            row[name + "_finite"] = int(
                sensor_data["finite"]
            )

        else:
            for field in [
                "timestamp",
                "raw_bytes",
                "quality",
                "mean",
                "finite"
            ]:
                row[name + "_" + field] = None

    rows.append(row)

assert len(rows) == TICKS

csv_path = output / "sensor_telemetry.csv"

with csv_path.open("w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

distance = sum(
    math.hypot(
        current["x"] - previous["x"],
        current["y"] - previous["y"]
    )
    for previous, current
    in zip(trajectory[:-1], trajectory[1:])
)

speeds = [
    item["speed_kmh"]
    for item in trajectory
]

collision_events = [
    event for event in collisions
    if event["frame"] in expected_frames
]

summary = {
    "run_id": run_id,
    "map": roadmap.name,
    "weather": os.environ["TEST_WEATHER"],
    "seed": SEED,
    "expected_frames": TICKS,
    "recorded_frames": len(rows),
    "sensor_frames_received": counts,
    "sensor_frames_valid": valid_counts,
    "common_sensor_frames": common_frames,
    "synchronization_rate":
        common_frames / TICKS,
    "mean_speed_kmh": float(np.mean(speeds)),
    "max_speed_kmh": float(np.max(speeds)),
    "distance_travelled_m": float(distance),
    "collision_count": len(collision_events),
    "collision_events": collision_events,
    "callback_errors": errors,
    "cleanup_errors": cleanup_errors,
    "injected_faults": False
}

checks = {
    "expected_frame_count": len(rows) == TICKS,
    "sensor_synchronization":
        common_frames / TICKS >= 0.95,
    "valid_camera": valid_counts["camera"] >= 0.95 * TICKS,
    "valid_lidar": valid_counts["lidar"] >= 0.95 * TICKS,
    "valid_radar": valid_counts["radar"] >= 0.95 * TICKS,
    "vehicle_moved": distance >= 20.0,
    "vehicle_speed": max(speeds) >= 7.2,
    "no_callback_errors": len(errors) == 0,
    "cleanup_success": len(cleanup_errors) == 0
}

summary["stationary_frames"] = int(
    sum(speed <= 0.5 for speed in speeds)
)

summary["moving_frames"] = int(
    sum(speed >= 5.0 for speed in speeds)
)

summary["motion_coverage_verified"] = (
    summary["stationary_frames"] >= 200
    and summary["moving_frames"] >= 200
)

summary["collection_scope"] = "final_independent"

summary["checks"] = checks
summary["all_passed"] = all(
    checks[name] for name in [
        "expected_frame_count",
        "no_callback_errors",
        "cleanup_success"
    ]
)
summary["quality_and_movement_checks"] = checks


with (output / "results.json").open("w") as file:
    json.dump(summary, file, indent=4)

print("\n===== PILOT RESULTS =====")

print(json.dumps(summary, indent=4))

print("\n===== VERIFICATION =====")

for name, passed in checks.items():
    print(
        "[PASS]" if passed else "[FAIL]",
        name
    )

print("\nDataset:", csv_path)

if not summary["all_passed"]:
    raise RuntimeError(
        "Moving pilot did not meet all criteria. "
        "Inspect results.json before continuing."
    )

print("\nMOVING VEHICLE PILOT PASSED")
