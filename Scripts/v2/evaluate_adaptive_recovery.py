import sys
import json
import hashlib
import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import (
    observable_faults, build_features
)

from recovery_supervisor import RecoverySupervisor

from adaptive_supervisor import AdaptiveRecoverySupervisor

OUT = ROOT / "Results/v2/adaptive_recovery"
CONFIG = ROOT / "Configs/v2"

OUT.mkdir(parents=True, exist_ok=True)
CONFIG.mkdir(parents=True, exist_ok=True)

protected = [
    ROOT / "Scripts/recovery_supervisor.py",
    ROOT / "Configs/recovery_policy.json",
    ROOT / "Models/proposed/history_aware_recurrence.joblib",
    ROOT / "Models/baseline_prediction/gradient_boosting.joblib"
]

hashes = {
    str(path): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in protected
}

print("===== ADAPTIVE SUPERVISOR UNIT TESTS =====")

unit = AdaptiveRecoverySupervisor()

answer = unit.step(
    [True, True, False],
    [0.0, 0.0, 0.0]
)

assert answer["mode"] == "fallback"

assert answer["quarantined"][:2].all()

print("[PASS] Active fault override and fallback")

for _ in range(60):
    answer = unit.step(
        [False, False, False],
        [np.nan, 0.99, 0.0]
    )

assert answer["quarantined"][:2].all()

print("[PASS] Unknown and high-risk restoration blocked")

answer = unit.step(
    [False, False, False],
    [0.01, 0.01, 0.0]
)

assert answer["quarantined"][:2].all()

answer = unit.step(
    [False, False, False],
    [0.01, 0.01, 0.0]
)

assert answer["restored"][:2].all()

print("[PASS] Consecutive confirmation required")

print("===== LOADING VALIDATION DATA ONLY =====")

manifest = pd.read_csv(
    ROOT / "Datasets/processed/research_dataset/dataset_manifest.csv"
)

validation = manifest[
    manifest["split"] == "validation"
]

assert len(validation) == 48

full_model = joblib.load(protected[2])["model"]
short_model = joblib.load(protected[3])["model"]

policy = json.loads(
    protected[1].read_text()
)["policies"]

episodes = []

for index, row in enumerate(
    validation.to_dict("records"), 1
):

    with np.load(
        row["observation_path"],
        allow_pickle=False
    ) as file:
        x = file["x"]

    n = len(x)

    t = np.repeat(np.arange(59, n), 3)
    s = np.tile(np.arange(3), n - 59)

    full_risk = np.full((n, 3), np.nan)
    short_risk = np.full((n, 3), np.nan)

    full_risk[t, s] = full_model.predict_proba(
        build_features(
            x, t, s, include_memory=True
        )
    )[:, 1]

    short_risk[t, s] = short_model.predict_proba(
        build_features(
            x, t, s, include_memory=False
        )
    )[:, 1]

    with np.load(
        row["label_path"],
        allow_pickle=False
    ) as file:

        active = file["failure_active"].astype(bool)
        onset = file["failure_onset"].astype(bool)

    future = np.zeros_like(active)

    for offset in range(1, 21):
        future[:-offset] |= onset[offset:]

    episodes.append({
        "episode_id": row["episode_id"],
        "parent_episode_id": row["parent_episode_id"],
        "faults": observable_faults(x),
        "active": active,
        "future": future,
        "full_risk": full_risk,
        "short_risk": short_risk
    })

    if index % 8 == 0:
        print("Prepared episodes:", index, "/ 48")

def replay(episode, name, parameters):

    if name == "original":
        supervisor = RecoverySupervisor(**parameters)
        risk = episode["full_risk"]

    elif name == "short_history":
        supervisor = RecoverySupervisor(**parameters)
        risk = episode["short_risk"]

    else:
        supervisor = AdaptiveRecoverySupervisor(**parameters)
        risk = episode["full_risk"]

    faults = episode["faults"]

    quarantine = np.zeros_like(faults)
    restored = np.zeros_like(faults)

    for t in range(len(faults)):

        result = supervisor.step(faults[t], risk[t])

        quarantine[t] = result["quarantined"]
        restored[t] = result["restored"]

    assert not np.any(faults & ~quarantine)

    active = episode["active"]

    evaluable = restored.copy()
    evaluable[-20:] = False

    premature = evaluable & (
        active | episode["future"]
    )

    modes = quarantine.sum(axis=1)

    return {
        "policy": name,
        "episode_id": episode["episode_id"],
        "parent_episode_id": episode["parent_episode_id"],
        "unsafe_frames": int((active & ~quarantine).sum()),
        "withheld_frames": int((~active & quarantine).sum()),
        "restorations": int(evaluable.sum()),
        "premature": int(premature.sum()),
        "normal_frames": int((modes == 0).sum()),
        "degraded_frames": int((modes == 1).sum()),
        "fallback_frames": int((modes >= 2).sum()),
        "total_frames": len(faults),
        "mode_switches": int(
            (modes[1:] != modes[:-1]).sum()
        )
    }

def evaluate(name, parameters):

    rows = [
        replay(episode, name, parameters)
        for episode in episodes
    ]

    frame = pd.DataFrame(rows)

    metrics = {}

    for key in [
        "unsafe_frames", "withheld_frames",
        "restorations", "premature",
        "normal_frames", "degraded_frames",
        "fallback_frames", "total_frames",
        "mode_switches"
    ]:
        metrics[key] = int(frame[key].sum())

    metrics["normal_rate"] = (
        metrics["normal_frames"] / metrics["total_frames"]
    )

    metrics["premature_rate"] = (
        metrics["premature"]
        / max(metrics["restorations"], 1)
    )

    metrics["cost"] = (
        5 * metrics["unsafe_frames"]
        + 20 * metrics["premature"]
        + 0.1 * metrics["withheld_frames"]
    )

    metrics["policy"] = name

    return metrics, rows

print("===== REFERENCE POLICY REPRODUCTION =====")

original, original_rows = evaluate(
    "original",
    policy["proposed_risk_aware"]
)

short, short_rows = evaluate(
    "short_history",
    policy["short_history_predictive"]
)

assert original["total_frames"] == 57600
assert original["unsafe_frames"] == 49
assert original["withheld_frames"] == 16811
assert original["premature"] == 67
assert original["normal_frames"] == 37438

assert short["normal_frames"] == 41920
assert short["premature"] == 112

print("[PASS] Original validation reference reproduced")

print("===== ADAPTIVE POLICY SEARCH =====")

candidates = []
all_rows = original_rows + short_rows
parameters_by_name = {}

for i, (initial, maximum, ramp) in enumerate(
    itertools.product(
        [0.10, 0.20],
        [0.30, 0.40, 0.50],
        [20, 50]
    ),
    1
):

    name = f"adaptive_{i:02d}"

    parameters = {
        "dwell_frames": 5,
        "initial_threshold": initial,
        "maximum_threshold": maximum,
        "ramp_frames": ramp,
        "confirmation_frames": 2
    }

    metrics, rows = evaluate(name, parameters)

    all_rows.extend(rows)

    metrics.update(parameters)

    metrics["feasible"] = bool(
        metrics["unsafe_frames"] <= original["unsafe_frames"]
        and metrics["premature_rate"] <= original["premature_rate"]
        and metrics["premature"] <= short["premature"]
        and metrics["normal_rate"] > original["normal_rate"]
        and metrics["withheld_frames"] < original["withheld_frames"]
    )

    candidates.append(metrics)
    parameters_by_name[name] = parameters

    print(
        name,
        "| Availability:", round(metrics["normal_rate"], 4),
        "| Unsafe:", metrics["unsafe_frames"],
        "| Premature rate:", round(metrics["premature_rate"], 4),
        "| Feasible:", metrics["feasible"],
        flush=True
    )

feasible = [
    item for item in candidates
    if item["feasible"]
]

if feasible:

    selected = sorted(
        feasible,
        key=lambda item: (
            -item["normal_rate"],
            item["premature_rate"],
            item["cost"]
        )
    )[0]

    selected_name = selected["policy"]

    config = {
        "policy": selected_name,
        "parameters": parameters_by_name[selected_name],
        "adaptive_selected": True
    }

else:

    selected = original

    config = {
        "policy": "original",
        "parameters": policy["proposed_risk_aware"],
        "adaptive_selected": False
    }

config["selection_split"] = "validation"
config["independent_test_required"] = True

pd.DataFrame(candidates).to_csv(
    OUT / "adaptive_candidates.csv", index=False
)

pd.DataFrame(all_rows).to_csv(
    OUT / "episode_metrics.csv", index=False
)

comparison = pd.DataFrame([
    {"comparison": "original", **original},
    {"comparison": "short_history", **short},
    {"comparison": "selected", **selected}
])

comparison.to_csv(
    OUT / "validation_comparison.csv", index=False
)

(CONFIG / "adaptive_recovery.json").write_text(
    json.dumps(config, indent=2)
)

for path in protected:
    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == hashes[str(path)]

report = {
    "selection_split": "validation",
    "validation_episodes": len(episodes),
    "independent_parent_episodes": int(
        validation["parent_episode_id"].nunique()
    ),
    "candidate_policies": len(candidates),
    "feasible_candidates": len(feasible),
    "selected_configuration": config,
    "original_availability": original["normal_rate"],
    "selected_availability": selected["normal_rate"],
    "availability_change_percentage_points": (
        selected["normal_rate"] - original["normal_rate"]
    ) * 100,
    "original_healthy_withheld_frames": original["withheld_frames"],
    "selected_healthy_withheld_frames": selected["withheld_frames"],
    "protected_artifacts_unchanged": True,
    "heldout_test_evaluated": False,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=2)
)

print("===== FINAL VALIDATION COMPARISON =====")

print(comparison[[
    "comparison",
    "normal_rate",
    "unsafe_frames",
    "withheld_frames",
    "premature",
    "premature_rate",
    "cost"
]].to_string(index=False))

print(json.dumps(report, indent=2))

if not feasible:
    print(
        "No adaptive candidate satisfied every constraint. "
        "Original policy retained."
    )

print("STEP 43 IMPLEMENTATION CHECKS PASSED")
