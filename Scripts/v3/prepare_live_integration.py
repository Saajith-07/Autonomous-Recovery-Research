import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()

OUT = ROOT / "Results/v3/vehicle_trials"

FREEZE = OUT / "live_artifacts.json"


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def replace_once(source, old, new):

    assert source.count(old) == 1, old

    return source.replace(old, new, 1)


def replace_section(source, start, end, replacement):

    left = source.index(start)

    right = source.index(end, left)

    return (
        source[:left] +
        replacement +
        source[right:]
    )


def write_preserved(path, content):

    if path.exists():

        assert path.read_text() == content, (
            "Existing V3 implementation differs: " +
            str(path)
        )

    else:

        path.write_text(content)


controller_source = (
    ROOT / "Scripts/v2/vehicle_episode.py"
)

worker_source = (
    ROOT / "Scripts/v2/vehicle_recovery_worker.py"
)

original_hashes = {
    controller_source: digest(controller_source),
    worker_source: digest(worker_source)
}

controller = controller_source.read_text()

controller = replace_once(
    controller,
    "import os\n",
    "import os\nimport csv\n"
)

controller = replace_once(
    controller,
    'OUT = ROOT / "Results/v2/vehicle_trials" / run_id',
    'OUT = ROOT / "Results/v3/vehicle_trials" / run_id'
)

controller = replace_once(
    controller,
    '"Scripts/v2/vehicle_recovery_worker.py"',
    '"Scripts/v3/vehicle_recovery_worker.py"'
)

controller = replace_section(
    controller,
    'protocol = json.loads(',
    'def missing():',
    '''
manifest_path = (
    ROOT /
    "Results/v3/independent_protocol/trial_manifest.csv"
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
        if int(schedule[step][sensor]) == 1
    ]

'''
)

controller = replace_section(
    controller,
    "    for point in points:",
    "    assert vehicle is not None",
    '''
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

'''
)

controller = replace_once(
    controller,
    '"observations": telemetry,',
    '''"observations": telemetry,
                "source_speed_kmh": source_frame["speed_kmh"],'''
)

controller = replace_once(
    controller,
    '"fault_family": scenario["fault_family"],',
    '''"fault_family": scenario["fault_family"],
    "scenario_id": scenario["scenario_id"],
    "fault_schedule_sha256": scenario["fault_schedule_sha256"],'''
)

write_preserved(
    ROOT / "Scripts/v3/vehicle_episode.py",
    controller
)

print("[PASS] Isolated V3 CARLA controller generated")

worker = worker_source.read_text()

worker = replace_once(
    worker,
    "import joblib\n",
    '''import joblib

from streaming_recurrence import StreamingRecurrence
from fallback_aware_supervisor import FallbackAwareSupervisor
from risk_calibration import apply_calibration
'''
)

worker = replace_section(
    worker,
    'if policy_name == "v2_conservative":',
    'SENSORS = ["camera", "lidar", "radar"]',
    '''
calibration = None
stream = None

if policy_name == "proposed_v3":

    checkpoint = joblib.load(
        "Models/proposed/history_aware_recurrence.joblib"
    )

    with open(
        "Configs/v3/frozen_recovery_policy.json"
    ) as file:

        frozen_policy = json.load(file)

    assert frozen_policy["improved_policy_selected"]

    policy = frozen_policy["selected_policy"]["parameters"]

    assert (
        frozen_policy["selected_policy"]["supervisor"]
        == "fallback_aware"
    )

    supervisor = FallbackAwareSupervisor(**policy)

    with open(
        frozen_policy["calibrator_path"]
    ) as file:

        calibration = json.load(file)

    stream = StreamingRecurrence()

    include_memory = True

elif policy_name == "proposed_risk_aware":

    checkpoint = joblib.load(
        "Models/proposed/history_aware_recurrence.joblib"
    )

    policy = config[policy_name]

    supervisor = RecoverySupervisor(**policy)

    include_memory = True

elif policy_name == "short_history_predictive":

    checkpoint = joblib.load(
        "Models/baseline_prediction/gradient_boosting.joblib"
    )

    policy = config[policy_name]

    supervisor = RecoverySupervisor(**policy)

    include_memory = False

else:

    raise ValueError(policy_name)

model = checkpoint["model"]

'''
)

worker = replace_once(
    worker,
    "history = []",
    "history = []\nprocessed_steps = 0"
)

worker = replace_section(
    worker,
    '        assert request["step"] == len(history)',
    '        result = supervisor.step(',
    '''
        assert request["step"] == processed_steps

        processed_steps += 1

        observation = normalize(request)

        probabilities = np.full(3, np.nan)

        raw_probabilities = np.full(3, np.nan)

        if policy_name == "proposed_v3":

            current_fault = observable_faults(
                observation[None, :, :]
            )[0]

            features = stream.update(observation)

            if features is not None:

                raw_probabilities = (
                    model.predict_proba(features)[:, 1]
                )

                probabilities = apply_calibration(
                    raw_probabilities,
                    calibration
                )

        else:

            history.append(observation)

            x = np.asarray(
                history, dtype=np.float32
            )

            current_fault = observable_faults(x)[-1]

            if len(history) >= 60:

                features = build_features(
                    x,
                    np.full(3, len(x) - 1),
                    np.arange(3),
                    include_memory=include_memory
                )

                raw_probabilities = (
                    model.predict_proba(features)[:, 1]
                )

                probabilities = raw_probabilities.copy()

'''
)

worker = replace_once(
    worker,
    '"worker_latency_ms": elapsed',
    '''"worker_latency_ms": elapsed,
            "normalized_observation": observation.tolist(),
            "raw_risk": [
                float(value)
                if np.isfinite(value) else None
                for value in raw_probabilities
            ],
            "fallback_restored": result.get(
                "fallback_restored",
                np.zeros(3, dtype=bool)
            ).tolist()'''
)

write_preserved(
    ROOT / "Scripts/v3/vehicle_recovery_worker.py",
    worker
)

for path, checksum in original_hashes.items():

    assert digest(path) == checksum

print("[PASS] Original V2 CARLA sources unchanged")
print("[PASS] Optimized V3 prediction worker generated")
print("[PASS] Raw and normalized observations retained")
