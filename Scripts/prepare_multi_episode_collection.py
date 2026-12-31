import csv
from pathlib import Path

source = Path("Scripts/collect_moving_pilot.py")

assert source.is_file(), "Verified pilot collector missing"

code = source.read_text()

def replace_once(old, new):
    global code

    assert code.count(old) == 1, (
        "Unexpected collector source: " + old[:80]
    )

    code = code.replace(old, new, 1)

print("===== PREPARING REUSABLE COLLECTOR =====")

replace_once(
    "SEED = 42",
    'SEED = int(os.environ.get("EPISODE_SEED", "42"))'
)

replace_once(
    "TICKS = 200",
    'TICKS = int(os.environ.get("EPISODE_TICKS", "1200"))'
)

replace_once(
    'run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")',
    'run_id = os.environ["EPISODE_ID"]'
)

replace_once(
    'output = ROOT / "Datasets/raw/moving_pilot" / run_id',
    'output = ROOT / "Datasets/raw/multi_episode" / run_id'
)

replace_once(
    "world = client.get_world()",
    '''MAP = os.environ["EPISODE_MAP"]
WEATHER = os.environ["EPISODE_WEATHER"]
SPLIT = os.environ["EPISODE_SPLIT"]

previous_world = client.get_world()

if len(previous_world.get_actors().filter("vehicle.*")):
    raise RuntimeError(
        "Existing vehicles detected. Dedicated CARLA instance required."
    )

client.set_timeout(120.0)

world = client.load_world(MAP)

client.set_timeout(30.0)

assert world.get_map().name.split("/")[-1] == MAP

print("[PASS] Loaded map:", MAP)
print("Dataset split:", SPLIT)
print("Weather:", WEATHER)'''
)

replace_once(
    "world.set_weather(carla.WeatherParameters.ClearNoon)",
    "world.set_weather(getattr(carla.WeatherParameters, WEATHER))"
)

replace_once(
    'print("[PASS] ClearNoon weather configured")',
    'print("[PASS] Weather configured:", WEATHER)'
)

replace_once(
    'row["weather"] = "ClearNoon"',
    'row["weather"] = WEATHER\n    row["split"] = SPLIT'
)

replace_once(
    '"weather": "ClearNoon",',
    '"weather": WEATHER,\n    "split": SPLIT,'
)

for name in ["camera", "lidar", "radar"]:

    replace_once(
        'valid_counts["' + name + '"] >= 190',
        'valid_counts["' + name + '"] >= math.ceil(TICKS * 0.95)'
    )

# Preserve collision evidence without excluding episodes
# solely because a collision occurred.
replace_once(
    '    "no_collision": len(collision_events) == 0,\n',
    ''
)

Path("Scripts/collect_episode.py").write_text(code)

print("[PASS] Multi-episode collector generated")
print("[PASS] Original pilot collector preserved")

print("\n===== GENERATING EXPERIMENT MANIFEST =====")

manifest = []

weathers = [
    "ClearNoon",
    "CloudyNoon",
    "WetNoon",
    "HardRainNoon"
]

def add_episode(split, town, weather, seed):

    episode_id = "{}_{}_{}_{}".format(
        split, town, weather, seed
    )

    manifest.append({
        "episode_id": episode_id,
        "split": split,
        "map": town,
        "weather": weather,
        "seed": seed,
        "ticks": 1200
    })

for map_index, town in enumerate(["Town01", "Town03"]):

    for seed_index, seed in enumerate([42, 43, 44]):

        for offset in [0, 1]:

            weather = weathers[
                (map_index + seed_index + offset) % 4
            ]

            add_episode(
                "train", town, weather, seed
            )

    for seed_index, seed in enumerate([45, 46]):

        for offset in [0, 2]:

            weather = weathers[
                (map_index + seed_index + offset) % 4
            ]

            add_episode(
                "validation", town, weather, seed
            )

    for seed_index, seed in enumerate(
        [47, 48, 49, 50, 51]
    ):

        weather = weathers[
            (map_index + seed_index) % 4
        ]

        add_episode(
            "test_id", town, weather, seed
        )

for town in ["Town02", "Town04", "Town05"]:

    add_episode(
        "test_unseen_map", town, "ClearNoon", 47
    )

    add_episode(
        "test_unseen_map", town, "HardRainNoon", 48
    )

for town in ["Town01", "Town03"]:

    add_episode(
        "test_unseen_weather",
        town,
        "WetCloudySunset",
        49
    )

    add_episode(
        "test_unseen_weather",
        town,
        "HardRainSunset",
        50
    )

assert len(manifest) == 40

assert len({
    row["episode_id"] for row in manifest
}) == 40

manifest_path = Path(
    "Configs/episode_manifest.csv"
)

with manifest_path.open("w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(manifest[0].keys())
    )

    writer.writeheader()
    writer.writerows(manifest)

from collections import Counter

counts = Counter(
    row["split"] for row in manifest
)

assert counts == {
    "train": 12,
    "validation": 8,
    "test_id": 10,
    "test_unseen_map": 6,
    "test_unseen_weather": 4
}

for split, count in counts.items():
    print(split, ":", count)

print("\nTotal episodes:", len(manifest))
print("Expected simulation frames:", 40 * 1200)
print("Expected sensor observations:", 40 * 1200 * 3)

print("\n[PASS] Experiment manifest verified")
