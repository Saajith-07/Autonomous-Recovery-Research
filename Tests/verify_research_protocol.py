from pathlib import Path
import subprocess
import yaml

root = Path.cwd()

config_path = root / "Configs/research_protocol.yaml"

with config_path.open() as f:
    cfg = yaml.safe_load(f)

print("=" * 65)
print("RESEARCH PROTOCOL VERIFICATION")
print("=" * 65)

sim = cfg["simulation"]
pred = cfg["prediction"]
evaluation = cfg["evaluation"]
scenarios = cfg["scenarios"]

assert sim["synchronous_mode"]
assert sim["moving_vehicle"]

assert abs(
    sim["frequency_hz"] * sim["fixed_delta_seconds"] - 1
) < 1e-9

assert pred["history_window_frames"] == (
    pred["history_window_seconds"] *
    pred["sampling_frequency_hz"]
)

assert pred["forecast_horizon_frames"] == (
    pred["forecast_horizon_seconds"] *
    pred["sampling_frequency_hz"]
)

print("[PASS] Simulation timing")
print("[PASS] Prediction history and horizon")

train = set(evaluation["training_seeds"])
validation = set(evaluation["validation_seeds"])
test = set(evaluation["test_seeds"])

assert not train.intersection(validation)
assert not train.intersection(test)
assert not validation.intersection(test)

print("[PASS] Independent dataset seeds")

assert not set(scenarios["training_maps"]).intersection(
    scenarios["unseen_test_maps"]
)

assert not set(scenarios["training_weather"]).intersection(
    scenarios["unseen_weather"]
)

print("[PASS] Unseen map and weather separation")

assert evaluation["split_unit"] == "complete_episode"
assert evaluation["prevent_data_leakage"]
assert evaluation["paired_scenario_comparison"]

print("[PASS] Data leakage prevention protocol")
print("[PASS] Paired experimental comparison")

repo = root / "Baselines/Dynamic_Simplex"

commit = subprocess.check_output(
    ["git", "-C", str(repo), "rev-parse", "HEAD"],
    text=True
).strip()

assert commit == cfg["baseline"]["commit"]

status = subprocess.check_output(
    ["git", "-C", str(repo), "status", "--porcelain"],
    text=True
).strip()

assert not status, "Original baseline repository was modified"

print("[PASS] Original baseline commit preserved")
print("[PASS] Original baseline working tree clean")

print("\n===== EXPERIMENTAL CONFIGURATION =====")
print("Simulation frequency:", sim["frequency_hz"], "Hz")
print("Episode duration:", sim["episode_duration_seconds"], "seconds")
print("History window:", pred["history_window_frames"], "frames")
print("Forecast horizon:", pred["forecast_horizon_frames"], "frames")
print("Fault scenarios:", len(cfg["faults"]["mechanisms"]))
print("Comparison methods:", len(cfg["models"]))
print("Training seeds:", len(train))
print("Validation seeds:", len(validation))
print("Testing seeds:", len(test))

print("\nExact original reproduction:",
      cfg["baseline"]["exact_reproduction_available"])

print("\nALL RESEARCH PROTOCOL CHECKS PASSED")
