import os
import sys
import json
import queue
import time
from pathlib import Path

import carla
import numpy as np
from PIL import Image

output = Path("Results/sensor_verification")
output.mkdir(parents=True, exist_ok=True)

client = carla.Client(
    os.environ["WIN_HOST"],
    int(os.environ.get("CARLA_PORT", 2000))
)
client.set_timeout(30.0)

world = client.get_world()
library = world.get_blueprint_library()

original_settings = world.get_settings()

actors = []
sensors = []
results = {}

queues = {
    "camera": queue.Queue(),
    "lidar": queue.Queue(),
    "radar": queue.Queue()
}

buffers = {
    name: {} for name in queues
}


def spawn_sensor(name, blueprint_id, attributes,
                 transform, vehicle):

    blueprint = library.find(blueprint_id)

    for key, value in attributes.items():
        blueprint.set_attribute(key, str(value))

    sensor = world.spawn_actor(
        blueprint,
        transform,
        attach_to=vehicle
    )

    actors.append(sensor)
    sensors.append(sensor)

    sensor.listen(queues[name].put)

    print("[PASS] Spawned", name, "ID:", sensor.id)

    return sensor


def drain_queues():
    for name, data_queue in queues.items():
        while True:
            try:
                data = data_queue.get_nowait()
                buffers[name][data.frame] = data
            except queue.Empty:
                break


try:
    print("===== SENSOR VERIFICATION =====")
    print("Map:", world.get_map().name)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    settings.no_rendering_mode = False

    world.apply_settings(settings)

    print("[PASS] Synchronous mode enabled")
    print("Simulation frequency: 10 Hz")

    # Spawn stationary test vehicle.

    vehicle_bp = library.find("vehicle.tesla.model3")
    vehicle = None

    for spawn in world.get_map().get_spawn_points():
        vehicle = world.try_spawn_actor(
            vehicle_bp, spawn
        )

        if vehicle is not None:
            break

    if vehicle is None:
        raise RuntimeError("Vehicle spawn failed")

    actors.append(vehicle)

    vehicle.apply_control(
        carla.VehicleControl(
            throttle=0.0,
            brake=1.0,
            hand_brake=True
        )
    )

    print("[PASS] Vehicle spawned:", vehicle.id)

    # RGB camera.

    spawn_sensor(
        "camera",
        "sensor.camera.rgb",
        {
            "image_size_x": 400,
            "image_size_y": 300,
            "fov": 90,
            "sensor_tick": 0.0
        },
        carla.Transform(
            carla.Location(x=1.5, z=2.4)
        ),
        vehicle
    )

    # LiDAR.

    spawn_sensor(
        "lidar",
        "sensor.lidar.ray_cast",
        {
            "channels": 16,
            "range": 50,
            "points_per_second": 16000,
            "rotation_frequency": 10,
            "sensor_tick": 0.0
        },
        carla.Transform(
            carla.Location(z=2.5)
        ),
        vehicle
    )

    # Radar.

    spawn_sensor(
        "radar",
        "sensor.other.radar",
        {
            "horizontal_fov": 35,
            "vertical_fov": 20,
            "range": 50,
            "points_per_second": 1500,
            "sensor_tick": 0.0
        },
        carla.Transform(
            carla.Location(x=2.0, z=1.0)
        ),
        vehicle
    )

    print("\n===== ACQUIRING SENSOR DATA =====")

    tick_frames = set()

    # Advance simulation while buffering measurements.

    for step in range(40):

        frame = world.tick()
        tick_frames.add(frame)

        time.sleep(0.05)
        drain_queues()

        if (step + 1) % 10 == 0:
            print(
                "Ticks:", step + 1,
                "| Camera:", len(buffers["camera"]),
                "| LiDAR:", len(buffers["lidar"]),
                "| Radar:", len(buffers["radar"])
            )

    # Collect any remaining delivered measurements.

    time.sleep(1.0)
    drain_queues()

    common_frames = (
        set(buffers["camera"])
        & set(buffers["lidar"])
        & set(buffers["radar"])
        & tick_frames
    )

    if not common_frames:
        raise RuntimeError(
            "No synchronized sensor frames found"
        )

    frame = max(common_frames)

    print("\n===== SYNCHRONIZATION =====")
    print("Common frames:", len(common_frames))
    print("Selected frame:", frame)

    camera_data = buffers["camera"][frame]
    lidar_data = buffers["lidar"][frame]
    radar_data = buffers["radar"][frame]

    # Validate RGB camera.

    camera_array = np.frombuffer(
        camera_data.raw_data,
        dtype=np.uint8
    ).reshape(
        camera_data.height,
        camera_data.width,
        4
    )

    rgb = camera_array[:, :, :3][:, :, ::-1].copy()

    Image.fromarray(rgb).save(output / "camera.png")

    camera_std = float(np.std(rgb))

    results["camera"] = {
        "frame": camera_data.frame,
        "width": camera_data.width,
        "height": camera_data.height,
        "raw_bytes": len(camera_data.raw_data),
        "pixel_std": camera_std,
        "passed": bool(
            rgb.shape == (300, 400, 3)
            and len(camera_data.raw_data) == 480000
            and camera_std > 0
        )
    }

    # Validate LiDAR point cloud.

    lidar_array = np.frombuffer(
        lidar_data.raw_data,
        dtype=np.float32
    ).reshape(-1, 4)

    np.save(output / "lidar.npy", lidar_array)

    results["lidar"] = {
        "frame": lidar_data.frame,
        "points": len(lidar_array),
        "finite": bool(
            np.isfinite(lidar_array).all()
        ),
        "passed": bool(
            len(lidar_array) > 0
            and np.isfinite(lidar_array).all()
        )
    }

    # Validate radar detections.

    radar_array = np.frombuffer(
        radar_data.raw_data,
        dtype=np.float32
    ).reshape(-1, 4)

    np.save(output / "radar.npy", radar_array)

    results["radar"] = {
        "frame": radar_data.frame,
        "detections": len(radar_array),
        "finite": bool(
            np.isfinite(radar_array).all()
        ),
        "passed": bool(
            len(radar_array) > 0
            and np.isfinite(radar_array).all()
        )
    }

    results["synchronization"] = {
        "frame": frame,
        "common_frames": len(common_frames),
        "passed": bool(
            camera_data.frame
            == lidar_data.frame
            == radar_data.frame
            == frame
        )
    }

    print("\n===== SENSOR RESULTS =====")

    for name, result in results.items():
        print(name.upper(), ":", result)

    all_passed = all(
        result["passed"]
        for result in results.values()
    )

    results["all_passed"] = all_passed

    with open(output / "results.json", "w") as f:
        json.dump(results, f, indent=4)

    print("\n===== FINAL RESULT =====")

    if all_passed:
        print("ALL SENSOR VERIFICATION TESTS PASSED")
    else:
        print("SENSOR VERIFICATION REQUIRES REVIEW")

    print("Results saved to:", output.resolve())

    if not all_passed:
        sys.exit(1)

finally:

    print("\n===== CLEANUP =====")

    for sensor in sensors:
        try:
            sensor.stop()
        except Exception as e:
            print("[WARNING] Sensor stop:", e)

    for actor in reversed(actors):
        try:
            actor.destroy()
        except Exception as e:
            print("[WARNING] Actor cleanup:", e)

    world.apply_settings(original_settings)

    print("[PASS] Original world settings restored")
