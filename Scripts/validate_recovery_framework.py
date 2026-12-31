import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from recurrence_memory import (
    observable_faults,
    build_features
)

from recovery_supervisor import RecoverySupervisor

DATA = Path(
    "Datasets/processed/research_dataset"
)

OUT = Path("Results/recovery")

OUT.mkdir(parents=True, exist_ok=True)

HORIZON = 20

print("=" * 65)
print("RISK-AWARE RECOVERY FRAMEWORK VERIFICATION")
print("=" * 65)

print("\n===== SUPERVISOR UNIT TESTS =====")

supervisor = RecoverySupervisor(
    dwell_frames=5,
    risk_threshold=0.4
)

supervisor.step(
    [True, False, False],
    [0.0, 0.0, 0.0]
)

assert supervisor.quarantined[0]

for _ in range(4):

    result = supervisor.step(
        [False, False, False],
        [0.1, 0.1, 0.1]
    )

    assert result["quarantined"][0]

print("[PASS] Minimum recovery interval enforced")

result = supervisor.step(
    [False, False, False],
    [0.9, 0.1, 0.1]
)

assert result["quarantined"][0]

print("[PASS] High recurrence risk blocks restoration")

result = supervisor.step(
    [False, False, False],
    [np.nan, 0.1, 0.1]
)

assert result["quarantined"][0]

print("[PASS] Unknown recurrence risk blocks restoration")

result = supervisor.step(
    [False, False, False],
    [0.1, 0.1, 0.1]
)

assert result["restored"][0]
assert not result["quarantined"][0]

print("[PASS] Stable low-risk recovery permits restoration")

result = supervisor.step(
    [True, True, False],
    [0.0, 0.0, 0.0]
)

assert result["mode"] == "fallback"

print("[PASS] Multiple unavailable sensors request fallback")

result = supervisor.step(
    [True, False, False],
    [0.0, 0.0, 0.0]
)

assert result["quarantined"][0]

print("[PASS] Active observable faults override predicted safety")

print("\n===== LOADING TRAINED PREDICTORS =====")

short_model = joblib.load(
    "Models/baseline_prediction/gradient_boosting.joblib"
)["model"]

proposed_model = joblib.load(
    "Models/proposed/history_aware_recurrence.joblib"
)["model"]

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

validation = manifest[
    manifest["split"] == "validation"
]

assert len(validation) == 48

episodes = []

detector_tp = 0
detector_fp = 0
detector_tn = 0
detector_fn = 0

print("\n===== OBSERVATION-ONLY RISK INFERENCE =====")

for index, entry in enumerate(
    validation.to_dict("records"), 1
):

    with np.load(
        entry["observation_path"],
        allow_pickle=False
    ) as file:

        x = file["x"]

    n = len(x)

    faults = observable_faults(x)

    t = np.repeat(
        np.arange(59, n), 3
    )

    s = np.tile(
        np.arange(3), n - 59
    )

    short_features = build_features(
        x, t, s,
        include_memory=False
    )

    proposed_features = build_features(
        x, t, s,
        include_memory=True
    )

    assert short_features.shape[1] == (
        short_model.n_features_in_
    )

    assert proposed_features.shape[1] == (
        proposed_model.n_features_in_
    )

    short_risks = np.full(
        (n, 3), np.nan
    )

    proposed_risks = np.full(
        (n, 3), np.nan
    )

    short_risks[t, s] = (
        short_model.predict_proba(
            short_features
        )[:, 1]
    )

    proposed_risks[t, s] = (
        proposed_model.predict_proba(
            proposed_features
        )[:, 1]
    )

    # Ground truth is loaded only for evaluation,
    # never passed to predictor or supervisor.

    with np.load(
        entry["label_path"],
        allow_pickle=False
    ) as file:

        active = file["failure_active"]
        onset = file["failure_onset"]

    detector_tp += int((faults & active).sum())
    detector_fp += int((faults & ~active).sum())
    detector_tn += int((~faults & ~active).sum())
    detector_fn += int((~faults & active).sum())

    future = np.zeros_like(
        active, dtype=bool
    )

    for offset in range(1, HORIZON + 1):

        future[:-offset] |= onset[offset:]

    episodes.append({
        "episode_id": entry["episode_id"],
        "parent_episode_id": entry["parent_episode_id"],
        "scenario": entry["scenario"],
        "faults": faults,
        "active": active,
        "future": future,
        "short_risks": short_risks,
        "proposed_risks": proposed_risks
    })

    if index % 8 == 0:

        print(
            "Validation episodes:",
            index, "/", len(validation),
            flush=True
        )

detector_metrics = {
    "precision": detector_tp / max(
        detector_tp + detector_fp, 1
    ),
    "recall": detector_tp / max(
        detector_tp + detector_fn, 1
    ),
    "false_positive_rate": detector_fp / max(
        detector_fp + detector_tn, 1
    ),
    "true_positive": detector_tp,
    "false_positive": detector_fp,
    "true_negative": detector_tn,
    "false_negative": detector_fn
}

print("\n===== OBSERVABLE FAILURE DETECTOR =====")

print(json.dumps(detector_metrics, indent=4))

with (OUT / "detector_metrics.json").open("w") as file:
    json.dump(detector_metrics, file, indent=4)

def replay(episode, name, dwell, threshold=None):

    supervisor = RecoverySupervisor(
        dwell_frames=dwell,
        risk_threshold=threshold
    )

    faults = episode["faults"]
    active = episode["active"]
    future = episode["future"]

    n = len(faults)

    quarantine = np.zeros_like(
        faults, dtype=bool
    )

    restored = np.zeros_like(
        faults, dtype=bool
    )

    if name == "short_history_predictive":

        probabilities = episode["short_risks"]

    elif name == "proposed_risk_aware":

        probabilities = episode["proposed_risks"]

    else:

        probabilities = np.full(
            faults.shape, np.nan
        )

    modes = []

    for t in range(n):

        result = supervisor.step(
            faults[t],
            probabilities[t]
        )

        quarantine[t] = result["quarantined"]
        restored[t] = result["restored"]

        modes.append(result["mode"])

    # An observable failure must always be quarantined.
    assert not np.any(
        faults & ~quarantine
    )

    unsafe_trusted = int(
        (active & ~quarantine).sum()
    )

    healthy_withheld = int(
        (~active & quarantine).sum()
    )

    # Exclude incomplete future horizons from the
    # premature-restoration rate.

    evaluable = restored.copy()

    evaluable[-HORIZON:] = False

    premature = evaluable & (
        active | future
    )

    recovery_count = int(
        evaluable.sum()
    )

    premature_count = int(
        premature.sum()
    )

    mode_switches = sum(
        modes[i] != modes[i - 1]
        for i in range(1, n)
    )

    # Explicit experimental cost, not a real-world
    # safety certification or monetary cost.

    cost = (
        5.0 * unsafe_trusted
        + 20.0 * premature_count
        + 0.1 * healthy_withheld
    )

    return {
        "policy": name,
        "episode_id": episode["episode_id"],
        "parent_episode_id": episode["parent_episode_id"],
        "scenario": episode["scenario"],
        "dwell_frames": dwell,
        "risk_threshold": threshold,
        "unsafe_trusted_sensor_frames": unsafe_trusted,
        "healthy_withheld_sensor_frames": healthy_withheld,
        "evaluable_restorations": recovery_count,
        "premature_restorations": premature_count,
        "controller_mode_switches": mode_switches,
        "normal_frames": modes.count("normal"),
        "degraded_frames": modes.count("degraded"),
        "fallback_frames": modes.count("fallback"),
        "cost": cost
    }

def evaluate_policy(name, dwell, threshold=None):

    return [
        replay(
            episode, name, dwell, threshold
        )
        for episode in episodes
    ]

def total_cost(rows):

    return sum(row["cost"] for row in rows)

print("\n===== RECOVERY POLICY VALIDATION =====")

selected = {}
all_rows = []
tuning_rows = []

for name, dwell in [
    ("reactive", 1),
    ("fixed_05_seconds", 5)
]:

    rows = evaluate_policy(name, dwell)

    selected[name] = {
        "dwell_frames": dwell,
        "risk_threshold": None
    }

    all_rows.extend(rows)

print("[PASS] Reactive and fixed recovery policies")

fixed_candidates = []

for dwell in [5, 10, 20, 30, 50]:

    rows = evaluate_policy(
        "tuned_fixed_recovery", dwell
    )

    score = total_cost(rows)

    fixed_candidates.append((
        score, dwell, rows
    ))

    tuning_rows.append({
        "policy": "tuned_fixed_recovery",
        "dwell_frames": dwell,
        "risk_threshold": None,
        "validation_cost": score
    })

_, dwell, rows = min(
    fixed_candidates,
    key=lambda item: item[0]
)

selected["tuned_fixed_recovery"] = {
    "dwell_frames": dwell,
    "risk_threshold": None
}

all_rows.extend(rows)

print(
    "[PASS] Tuned fixed interval:",
    dwell, "frames"
)

for name in [
    "short_history_predictive",
    "proposed_risk_aware"
]:

    candidates = []

    for threshold in [
        0.1, 0.2, 0.3, 0.4,
        0.5, 0.6, 0.8, 1.0
    ]:

        rows = evaluate_policy(
            name, 5, threshold
        )

        score = total_cost(rows)

        candidates.append((
            score, threshold, rows
        ))

        tuning_rows.append({
            "policy": name,
            "dwell_frames": 5,
            "risk_threshold": threshold,
            "validation_cost": score
        })

        print(
            name,
            "| Threshold:", threshold,
            "| Cost:", round(score, 2),
            flush=True
        )

    _, threshold, rows = min(
        candidates,
        key=lambda item: item[0]
    )

    selected[name] = {
        "dwell_frames": 5,
        "risk_threshold": threshold
    }

    all_rows.extend(rows)

    print(
        "[PASS] Selected threshold:",
        name, threshold
    )

results = pd.DataFrame(all_rows)

results.to_csv(
    OUT / "validation_episode_results.csv",
    index=False
)

pd.DataFrame(tuning_rows).to_csv(
    OUT / "policy_threshold_search.csv",
    index=False
)

summary = results.groupby("policy").agg({
    "unsafe_trusted_sensor_frames": "sum",
    "healthy_withheld_sensor_frames": "sum",
    "evaluable_restorations": "sum",
    "premature_restorations": "sum",
    "controller_mode_switches": "sum",
    "normal_frames": "sum",
    "degraded_frames": "sum",
    "fallback_frames": "sum",
    "cost": "sum"
}).reset_index()

denominator = (
    summary["evaluable_restorations"]
    .replace(0, np.nan)
)

summary["premature_restoration_rate"] = (
    summary["premature_restorations"]
    / denominator
)

summary["normal_operation_rate"] = (
    summary["normal_frames"]
    / (48 * 1200)
)

summary = summary.sort_values("cost")

summary.to_csv(
    OUT / "validation_policy_summary.csv",
    index=False
)

with open(
    "Configs/recovery_policy.json", "w"
) as file:

    json.dump({
        "selection_split": "validation",
        "policies": selected,
        "forecast_horizon_frames": 20,
        "cost_weights": {
            "unsafe_trusted_sensor_frame": 5.0,
            "premature_restoration": 20.0,
            "healthy_withheld_sensor_frame": 0.1
        }
    }, file, indent=4)

print("\n===== FINAL RECOVERY POLICY COMPARISON =====")

print(
    summary.round(4).to_string(index=False)
)

print("\n===== SELECTED POLICY CONFIGURATIONS =====")

print(json.dumps(selected, indent=4))

assert len(summary) == 5
assert len(results) == 48 * 5

print("\n[PASS] All five recovery strategies evaluated")
print("[PASS] Common observable failure detector used")
print("[PASS] Policy thresholds selected on validation only")
print("[PASS] Ground truth excluded from decision inputs")
print("[PASS] Held-out test datasets remain untouched")

print("\nRECOVERY FRAMEWORK VERIFICATION PASSED")
