from pathlib import Path

worker = Path(
    "Scripts/live_recovery_worker.py"
).read_text()

runner = Path(
    "Scripts/run_closed_loop.py"
).read_text()

def replace_once(text, old, new):

    assert text.count(old) == 1, old

    return text.replace(old, new, 1)

worker = replace_once(
    worker,
    "import sys",
    "import sys\nimport os"
)

worker = replace_once(
    worker,
    '''checkpoint = joblib.load(
    "Models/proposed/history_aware_recurrence.joblib"
)''',
    '''policy_name = os.environ["PAIR_POLICY"]

if policy_name == "proposed_risk_aware":

    checkpoint = joblib.load(
        "Models/proposed/history_aware_recurrence.joblib"
    )

else:

    checkpoint = joblib.load(
        "Models/baseline_prediction/gradient_boosting.joblib"
    )'''
)

worker = replace_once(
    worker,
    'policy = config["proposed_risk_aware"]',
    'policy = config[policy_name]'
)

worker = replace_once(
    worker,
    "if len(history) >= 60:",
    'if len(history) >= 60 and policy["risk_threshold"] is not None:'
)

worker = replace_once(
    worker,
    "include_memory=True",
    'include_memory=(policy_name == "proposed_risk_aware")'
)

runner = replace_once(
    runner,
    'OUT = ROOT / "Results/closed_loop" / run_id',
    '''run_id = os.environ["PAIR_ID"]

OUT = ROOT / "Results/paired_closed_loop" / run_id'''
)

runner = replace_once(
    runner,
    'world = client.load_world("Town03")',
    'world = client.load_world(os.environ["PAIR_MAP"])'
)

runner = replace_once(
    runner,
    '"Scripts/live_recovery_worker.py"',
    '"Scripts/paired_recovery_worker.py"'
)

runner = replace_once(
    runner,
    "carla.WeatherParameters.ClearNoon",
    'getattr(carla.WeatherParameters, os.environ["PAIR_WEATHER"])'
)

runner = replace_once(
    runner,
    "random.Random(42).shuffle(points)",
    'random.Random(int(os.environ["PAIR_SEED"])).shuffle(points)'
)

runner = replace_once(
    runner,
    '"run_id": run_id,',
    '''"run_id": run_id,
    "policy": os.environ["PAIR_POLICY"],
    "map": os.environ["PAIR_MAP"],
    "weather": os.environ["PAIR_WEATHER"],
    "seed": int(os.environ["PAIR_SEED"]),'''
)

# Preserve negative experimental outcomes instead
# of excluding runs for missing operating modes.

runner = replace_once(
    runner,
    '''assert summary["all_passed"], (
    "Closed-loop integration checks failed"
)''',
    '''if not summary["all_passed"]:

    print(
        "Some behavioural checks failed;",
        "outcome preserved for comparative evaluation"
    )'''
)

runner = replace_once(
    runner,
    "LIVE CLOSED-LOOP INTEGRATION PASSED",
    "PAIRED CARLA TRIAL FINISHED"
)

Path(
    "Scripts/paired_recovery_worker.py"
).write_text(worker)

Path(
    "Scripts/run_paired_episode.py"
).write_text(runner)

print("[PASS] Paired evaluation scripts prepared")
print("[PASS] Original integration scripts preserved")
