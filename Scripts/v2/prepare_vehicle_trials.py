import hashlib
import json
import random

from pathlib import Path

ROOT = Path.cwd()

controller_path = ROOT / "Scripts/run_paired_episode.py"
worker_path = ROOT / "Scripts/paired_recovery_worker.py"

source = controller_path.read_text()
worker = worker_path.read_text()

def replace_once(text, old, new):
    assert text.count(old) == 1, old[:180]
    return text.replace(old, new, 1)

source = replace_once(
    source,
    "import os\n",
    "import os\nimport hashlib\n"
)

source = replace_once(
    source,
    'OUT = ROOT / "Results/paired_closed_loop" / run_id',
    'OUT = ROOT / "Results/v2/vehicle_trials" / run_id'
)

source = replace_once(
    source,
    "TICKS = 320",
    "TICKS = 600"
)

source = replace_once(
    source,
    '"Scripts/paired_recovery_worker.py"',
    '"Scripts/v2/vehicle_recovery_worker.py"'
)

route_code = '''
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

    if mode in ["fallback", "collision_stop", "goal_stop"]:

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

protocol = json.loads(
    (ROOT / "Configs/v2/vehicle_protocol.json").read_text()
)

scenario = next(
    item for item in protocol["scenarios"]
    if item["seed"] == int(os.environ["PAIR_SEED"])
)

def injected_sensors(step):

    return [
        sensor for sensor in SENSORS
        if any(
            event["sensor"] == sensor
            and event["start"] <= step < event["end"]
            for event in scenario["fault_events"]
        )
    ]

'''

begin = source.index("def command_vehicle(mode):")
end = source.index("def missing():", begin)

source = source[:begin] + route_code + source[end:]

old_spawn = '''    for point in points:

        vehicle = world.try_spawn_actor(
            blueprint, point
        )

        if vehicle is not None:
            break

    assert vehicle is not None

    actors.append(vehicle)'''

new_spawn = '''    for point in points:

        proposed_route = build_route(point)

        if proposed_route is None:
            continue

        vehicle = world.try_spawn_actor(
            blueprint, point
        )

        if vehicle is not None:

            route_points = proposed_route

            route_metadata = {
                "spawn": [
                    point.location.x,
                    point.location.y,
                    point.location.z,
                    point.rotation.yaw
                ],
                "waypoints": [
                    [loc.x, loc.y, loc.z]
                    for loc in route_points
                ]
            }

            route_hash = hashlib.sha256(
                json.dumps(
                    route_metadata, sort_keys=True
                ).encode()
            ).hexdigest()

            (OUT / "route.json").write_text(
                json.dumps(route_metadata, indent=2)
            )

            break

    assert vehicle is not None
    actors.append(vehicle)
    assert len(route_points) == 41'''

source = replace_once(source, old_spawn, new_spawn)

source = replace_once(
    source,
    "            injected = injected_sensors(step)",
    """            raw_observations = {
                name: dict(value)
                for name, value in telemetry.items()
            }

            injected = injected_sensors(step)"""
)

source = replace_once(
    source,
    '            mode = response["mode"]',
    '''            update_route(location, step)

            mode = response["mode"]

            if route_goal_step is not None:
                mode = "goal_stop"'''
)

source = replace_once(
    source,
    '                "observations": telemetry,',
    '''                "observations": telemetry,
                "raw_observations": raw_observations,
                "route_progress": (
                    route_cursor / len(route_points)
                ),
                "route_completed": (
                    route_goal_step is not None
                ),'''
)

source = replace_once(
    source,
    '    "collision_callbacks": len(collisions),',
    '''    "collision_callbacks": len(collisions),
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
    "fault_family": scenario["fault_family"],'''
)

worker = replace_once(
    worker,
    "import sys\n",
    '''import sys
from pathlib import Path

sys.path.insert(
    0, str(Path.cwd() / "Scripts")
)
'''
)

begin = worker.index('if policy_name == "proposed_risk_aware":')
end = worker.index('supervisor = RecoverySupervisor(', begin)

worker = worker[:begin] + '''
if policy_name == "v2_conservative":

    checkpoint = joblib.load(
        "Models/v2/robust_predictor.joblib"
    )

    policy = {
        "dwell_frames": 5,
        "risk_threshold": 0.10
    }

elif policy_name == "proposed_risk_aware":

    checkpoint = joblib.load(
        "Models/proposed/history_aware_recurrence.joblib"
    )

    policy = config[policy_name]

else:

    checkpoint = joblib.load(
        "Models/baseline_prediction/gradient_boosting.joblib"
    )

    policy = config[policy_name]

model = checkpoint["model"]

include_memory = checkpoint.get(
    "include_memory",
    policy_name == "proposed_risk_aware"
)

''' + worker[end:]

worker = replace_once(
    worker,
    'include_memory=(policy_name == "proposed_risk_aware")',
    'include_memory=include_memory'
)

controller = ROOT / "Scripts/v2/vehicle_episode.py"
recovery_worker = ROOT / "Scripts/v2/vehicle_recovery_worker.py"

controller.write_text(source)
recovery_worker.write_text(worker)

compile(source, str(controller), "exec")
compile(worker, str(recovery_worker), "exec")

print("[PASS] Isolated route controller generated")
print("[PASS] Three-policy prediction worker generated")

scenarios = []

conditions = [
    ("Town01", "ClearNoon"),
    ("Town02", "WetCloudySunset"),
    ("Town03", "HardRainNoon"),
    ("Town04", "ClearSunset"),
    ("Town05", "HardRainSunset"),
    ("Town03", "CloudyNoon")
]

for index, (town, weather) in enumerate(conditions):

    seed = 201 + index
    rng = random.Random(seed + 31000)

    events = []

    family = (
        "shared_bursts" if index % 2 == 0
        else "memoryless_dropouts"
    )

    if family == "shared_bursts":

        start = rng.randint(75, 95)

        while start < 540:

            affected = rng.sample(
                ["camera", "lidar", "radar"],
                rng.choice([1, 2, 3])
            )

            duration = rng.randint(5, 22)

            for sensor in affected:

                jitter = rng.randint(0, 3)

                events.append({
                    "sensor": sensor,
                    "start": start + jitter,
                    "end": start + jitter + duration
                })

            start += duration + rng.randint(8, 80)

    else:

        for sensor in ["camera", "lidar", "radar"]:

            t = 60

            while t < 580:

                if rng.random() < 0.018:

                    duration = rng.randint(4, 18)

                    events.append({
                        "sensor": sensor,
                        "start": t,
                        "end": t + duration
                    })

                    t += duration

                else:
                    t += 1

    scenarios.append({
        "map": town,
        "weather": weather,
        "seed": seed,
        "frames": 600,
        "fault_family": family,
        "fault_events": events
    })

protected = [
    controller_path,
    worker_path,
    controller,
    recovery_worker,
    ROOT / "Scripts/recurrence_memory.py",
    ROOT / "Scripts/recovery_supervisor.py",
    ROOT / "Configs/recovery_policy.json",
    ROOT / "Configs/v2/frozen_recovery_policy.json",
    ROOT / "Models/v2/robust_predictor.joblib",
    ROOT / "Models/proposed/history_aware_recurrence.joblib",
    ROOT / "Models/baseline_prediction/gradient_boosting.joblib",
    ROOT / "Datasets/processed/research_dataset/training_scaler.json"
]

hashes = {
    str(path.relative_to(ROOT)): hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    for path in protected
}

protocol = {
    "scenarios": scenarios,
    "policies": [
        "short_history_predictive",
        "proposed_risk_aware",
        "v2_conservative"
    ],
    "route_waypoints": 41,
    "waypoint_spacing_m": 2.0,
    "goal_tolerance_m": 3.0,
    "v2_conservative_is_exploratory": True,
    "prediction_evaluation_reference": "short_history_predictive",
    "primary_vehicle_metrics": [
        "collision_free_completion",
        "collision_incident",
        "route_progress"
    ],
    "bootstrap_unit": "route_scenario",
    "artifact_hashes": hashes
}

path = ROOT / "Configs/v2/vehicle_protocol.json"

if path.exists():

    assert json.loads(path.read_text()) == protocol, (
        "Frozen protocol differs"
    )

else:

    assert not list(
        (ROOT / "Results/v2/vehicle_trials").glob(
            "*/live_trace.jsonl"
        )
    )

    path.write_text(json.dumps(protocol, indent=2))

print("[PASS] Six fresh route scenarios frozen")
print("[PASS] Matched fault schedules frozen")
print("[PASS] Model and controller hashes recorded")
print("[PASS] Original research scripts preserved")
