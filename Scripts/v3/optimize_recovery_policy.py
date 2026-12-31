import sys
import json
import time
import hashlib

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import (
    observable_faults,
    build_features
)

from recovery_supervisor import RecoverySupervisor

from fallback_aware_supervisor import (
    FallbackAwareSupervisor
)

from risk_calibration import apply_calibration

DATA = ROOT / "Datasets/processed/research_dataset"

OUT = ROOT / "Results/v3/recovery"

HORIZON = 20

started = time.perf_counter()

print("=" * 65)
print("CALIBRATED FALLBACK-AWARE RECOVERY")
print("=" * 65)

print("\n===== SUPERVISOR UNIT TESTS =====")

supervisor = FallbackAwareSupervisor(
    dwell_frames=5,
    risk_threshold=0.15,
    fallback_threshold=0.30,
    fallback_dwell_frames=10,
    confirmation_frames=3
)

result = supervisor.step(
    [True, True, False],
    [0.0, 0.0, 0.0]
)

assert result["mode"] == "fallback"

assert result["quarantined"][:2].all()

for _ in range(12):

    result = supervisor.step(
        [False, False, False],
        [np.nan, np.nan, 0.0]
    )

    assert result["quarantined"][:2].all()

for _ in range(2):

    result = supervisor.step(
        [False, False, False],
        [0.20, 0.25, 0.0]
    )

    assert result["mode"] == "fallback"

result = supervisor.step(
    [False, False, False],
    [0.20, 0.25, 0.0]
)

assert result["mode"] == "degraded"

assert result["fallback_restored"].sum() == 1

assert result["fallback_restored"][0]

result = supervisor.step(
    [True, False, False],
    [0.0, 0.0, 0.0]
)

assert result["quarantined"][0]

print("[PASS] Active faults override recovery")
print("[PASS] Unknown risk prevents restoration")
print("[PASS] Consecutive confirmation enforced")
print("[PASS] Controlled fallback exit")
print("[PASS] Recurrent fault quarantined again")

print("\n===== PROTECTING MODEL CHECKPOINTS =====")

protected = {}

for path in [
    ROOT / "Models/proposed/history_aware_recurrence.joblib",
    ROOT / "Models/baseline_prediction/gradient_boosting.joblib",
    ROOT / "Models/v3/calibration/proposed_v1.json",
    ROOT / "Scripts/v3/streaming_recurrence.py"
]:

    protected[path] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

full = joblib.load(
    ROOT / "Models/proposed/history_aware_recurrence.joblib"
)["model"]

short = joblib.load(
    ROOT / "Models/baseline_prediction/gradient_boosting.joblib"
)["model"]

print("\n===== GROUPED OUT-OF-FOLD CALIBRATION =====")

reference = pd.read_csv(
    ROOT /
    "Results/v3/calibration/calibration_predictions.csv.gz"
)

assert len(reference) == 42593

folds = {}

for fold in sorted(
    reference["calibration_fold"].unique()
):

    train = reference[
        reference["calibration_fold"] != fold
    ]

    valid = reference[
        reference["calibration_fold"] == fold
    ]

    assert set(
        train["parent_episode_id"]
    ).isdisjoint(
        valid["parent_episode_id"]
    )

    p = np.clip(
        train["proposed_v1_original"].to_numpy(),
        1e-6,
        1 - 1e-6
    )

    logits = np.log(
        p / (1 - p)
    ).reshape(-1, 1)

    model = LogisticRegression(
        C=1000.0,
        max_iter=1000,
        solver="lbfgs"
    )

    model.fit(
        logits,
        train["target"]
    )

    if model.coef_[0, 0] <= 0:

        config = {
            "method": "identity"
        }

    else:

        config = {
            "method": "platt",
            "coefficient": float(
                model.coef_[0, 0]
            ),
            "intercept": float(
                model.intercept_[0]
            )
        }

    reconstructed = apply_calibration(
        valid["proposed_v1_original"],
        config
    )

    np.testing.assert_allclose(
        reconstructed,
        valid["proposed_v1_cross_fitted"],
        atol=1e-8,
        rtol=1e-8
    )

    folds[int(fold)] = config

parent_folds = reference.groupby(
    "parent_episode_id"
)["calibration_fold"].first().to_dict()

assert len(parent_folds) == 8

print("[PASS] Grouped calibration reproduced")

print("\n===== PREPARING VALIDATION EPISODES =====")

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

validation = manifest[
    manifest["split"] == "validation"
]

assert len(validation) == 48

episodes = []


def resolve_path(value):

    path = Path(value)

    if path.is_file():
        return path

    return DATA / path


for index, row in enumerate(
    validation.to_dict("records"),
    1
):

    with np.load(
        resolve_path(row["observation_path"]),
        allow_pickle=False
    ) as file:

        x = file["x"]

    faults = observable_faults(x)

    n = len(x)

    frames = np.repeat(
        np.arange(59, n), 3
    )

    sensors = np.tile(
        np.arange(3),
        n - 59
    )

    features = build_features(
        x,
        frames,
        sensors,
        include_memory=True
    )

    raw = np.full((n, 3), np.nan)

    short_risk = np.full((n, 3), np.nan)

    raw[frames, sensors] = (
        full.predict_proba(features)[:, 1]
    )

    short_risk[frames, sensors] = (
        short.predict_proba(
            features[:, :102]
        )[:, 1]
    )

    fold = int(
        parent_folds[row["parent_episode_id"]]
    )

    calibrated = apply_calibration(
        raw,
        folds[fold]
    )

    with np.load(
        resolve_path(row["label_path"]),
        allow_pickle=False
    ) as file:

        active = file["failure_active"].astype(bool)

        onset = file["failure_onset"].astype(bool)

    future = np.zeros_like(
        active, dtype=bool
    )

    for offset in range(
        1, HORIZON + 1
    ):

        future[:-offset] |= onset[offset:]

    episodes.append({
        "episode_id": row["episode_id"],
        "parent_episode_id": row["parent_episode_id"],
        "scenario": row["scenario"],
        "faults": faults,
        "active": active,
        "future": future,
        "original": raw,
        "short": short_risk,
        "calibrated": calibrated
    })

    if index % 8 == 0:

        print(
            "Prepared:", index,
            "/", len(validation),
            flush=True
        )

print("[PASS] Ground truth reserved for evaluation")

print("\n===== DEFINING RECOVERY CANDIDATES =====")

policies = [
    {
        "name": "original",
        "supervisor": "fixed",
        "risk_source": "original",
        "parameters": {
            "dwell_frames": 5,
            "risk_threshold": 0.20
        }
    },
    {
        "name": "short_history",
        "supervisor": "fixed",
        "risk_source": "short",
        "parameters": {
            "dwell_frames": 5,
            "risk_threshold": 0.30
        }
    }
]

for threshold in [
    0.10, 0.15, 0.20, 0.25
]:

    policies.append({
        "name": "calibrated_fixed_" + str(threshold),
        "supervisor": "fixed",
        "risk_source": "calibrated",
        "parameters": {
            "dwell_frames": 5,
            "risk_threshold": threshold
        }
    })

for base in [0.10, 0.15, 0.20]:

    for rescue in [0.25, 0.30, 0.35]:

        for dwell in [10, 20]:

            policies.append({
                "name": (
                    "fallback_" +
                    str(base) + "_" +
                    str(rescue) + "_" +
                    str(dwell)
                ),
                "supervisor": "fallback_aware",
                "risk_source": "calibrated",
                "parameters": {
                    "dwell_frames": 5,
                    "risk_threshold": base,
                    "fallback_threshold": rescue,
                    "fallback_dwell_frames": dwell,
                    "confirmation_frames": 3
                }
            })

print("Policy configurations:", len(policies))


def replay(episode, policy):

    cls = (
        FallbackAwareSupervisor
        if policy["supervisor"] == "fallback_aware"
        else RecoverySupervisor
    )

    supervisor = cls(
        **policy["parameters"]
    )

    faults = episode["faults"]

    risks = episode[policy["risk_source"]]

    n = len(faults)

    quarantine = np.zeros_like(faults)

    restored = np.zeros_like(faults)

    modes = []

    rescue_count = 0

    for t in range(n):

        result = supervisor.step(
            faults[t], risks[t]
        )

        quarantine[t] = result["quarantined"]

        restored[t] = result["restored"]

        modes.append(result["mode"])

        if "fallback_restored" in result:

            rescue_count += int(
                result["fallback_restored"].sum()
            )

    assert not np.any(
        faults & ~quarantine
    )

    assert not np.any(
        restored & ~np.isfinite(risks)
    )

    evaluable = restored.copy()

    evaluable[-HORIZON:] = False

    premature = evaluable & (
        episode["active"] |
        episode["future"]
    )

    unsafe = int(
        (
            episode["active"] &
            ~quarantine
        ).sum()
    )

    withheld = int(
        (
            ~episode["active"] &
            quarantine
        ).sum()
    )

    return {
        "policy": policy["name"],
        "episode_id": episode["episode_id"],
        "parent_episode_id": episode["parent_episode_id"],
        "scenario": episode["scenario"],
        "frames": n,
        "normal": modes.count("normal"),
        "degraded": modes.count("degraded"),
        "fallback": modes.count("fallback"),
        "unsafe": unsafe,
        "withheld": withheld,
        "restorations": int(evaluable.sum()),
        "premature": int(premature.sum()),
        "fallback_restorations": rescue_count,
        "switches": sum(
            a != b
            for a, b in zip(modes[1:], modes[:-1])
        )
    }


print("\n===== MATCHED POLICY EVALUATION =====")

rows = []

for index, policy in enumerate(policies, 1):

    items = [
        replay(episode, policy)
        for episode in episodes
    ]

    rows.extend(items)

    frame = pd.DataFrame(items)

    print(
        index, "/", len(policies),
        policy["name"],
        "| Unsafe:", frame["unsafe"].sum(),
        "| Fallback rate:",
        round(
            frame["fallback"].sum() /
            frame["frames"].sum(), 4
        ),
        flush=True
    )

results = pd.DataFrame(rows)

results.to_csv(
    OUT / "episode_policy_results.csv",
    index=False
)

summary = results.groupby(
    "policy"
)[[
    "frames",
    "normal",
    "degraded",
    "fallback",
    "unsafe",
    "withheld",
    "restorations",
    "premature",
    "fallback_restorations",
    "switches"
]].sum().reset_index()

summary["normal_rate"] = (
    summary["normal"] / summary["frames"]
)

summary["fallback_rate"] = (
    summary["fallback"] / summary["frames"]
)

summary["premature_rate"] = (
    summary["premature"] /
    summary["restorations"].clip(lower=1)
)

summary["cost"] = (
    5 * summary["unsafe"] +
    20 * summary["premature"] +
    0.1 * summary["withheld"]
)

original = summary[
    summary["policy"] == "original"
].iloc[0]

baseline = summary[
    summary["policy"] == "short_history"
].iloc[0]

# Reproduce earlier V1 evidence before selection.

assert int(original["unsafe"]) == 49
assert int(original["withheld"]) == 16811
assert int(original["premature"]) == 67
assert int(original["restorations"]) == 355

assert int(baseline["unsafe"]) == 53

print("[PASS] Original validation results reproduced")

print("\n===== EXPLICIT DEVELOPMENT CONSTRAINTS =====")

constraints = {
    "maximum_unsafe_frames":
        int(min(
            baseline["unsafe"],
            original["unsafe"] + 5
        )),
    "maximum_premature_rate":
        float(original["premature_rate"] + 0.02),
    "maximum_premature_count":
        int(baseline["premature"]),
    "minimum_normal_rate":
        float(original["normal_rate"] - 0.01),
    "maximum_healthy_withholding":
        int(original["withheld"]),
    "fallback_rate_must_improve": True
}

print(json.dumps(constraints, indent=4))

summary["feasible"] = (
    ~summary["policy"].isin([
        "original",
        "short_history"
    ]) &
    (
        summary["unsafe"] <=
        constraints["maximum_unsafe_frames"]
    ) &
    (
        summary["premature_rate"] <=
        constraints["maximum_premature_rate"]
    ) &
    (
        summary["premature"] <=
        constraints["maximum_premature_count"]
    ) &
    (
        summary["normal_rate"] >=
        constraints["minimum_normal_rate"]
    ) &
    (
        summary["withheld"] <
        constraints["maximum_healthy_withholding"]
    ) &
    (
        summary["fallback_rate"] <
        original["fallback_rate"]
    )
)

print("\n===== COST SENSITIVITY ANALYSIS =====")

weight_settings = {
    "original": (5, 20, 0.1),
    "high_unsafe": (10, 20, 0.1),
    "high_recurrence": (5, 40, 0.1),
    "low_recurrence": (5, 10, 0.1),
    "high_withholding": (5, 20, 0.2),
    "low_withholding": (5, 20, 0.05),
    "availability_priority": (1, 5, 0.3)
}

sensitivity = []

for _, row in summary.iterrows():

    for setting, weights in weight_settings.items():

        a, b, c = weights

        cost = (
            a * row["unsafe"] +
            b * row["premature"] +
            c * row["withheld"]
        )

        reference_cost = (
            a * original["unsafe"] +
            b * original["premature"] +
            c * original["withheld"]
        )

        sensitivity.append({
            "policy": row["policy"],
            "setting": setting,
            "cost": float(cost),
            "cost_ratio_to_original":
                float(cost / reference_cost)
        })

pd.DataFrame(sensitivity).to_csv(
    OUT / "cost_sensitivity.csv",
    index=False
)

feasible = summary[
    summary["feasible"]
].sort_values([
    "fallback_rate",
    "normal_rate",
    "cost"
], ascending=[
    True, False, True
])

if len(feasible):

    selected_name = str(
        feasible.iloc[0]["policy"]
    )

    improved_policy_selected = True

else:

    selected_name = "original"

    improved_policy_selected = False

selected_policy = next(
    item for item in policies
    if item["name"] == selected_name
)

# Freeze a third experimental policy even if no
# candidate qualifies for replacing the original.

diagnostic_name = (
    selected_name
    if improved_policy_selected
    else "fallback_0.15_0.25_20"
)

diagnostic_policy = next(
    item for item in policies
    if item["name"] == diagnostic_name
)

selected_policy_result = summary[
    summary["policy"] == selected_name
].iloc[0]

configuration = {
    "selection_split": "grouped_validation",
    "selected_policy": selected_policy,
    "diagnostic_policy": diagnostic_policy,
    "constraints": constraints,
    "calibrator_path":
        "Models/v3/calibration/proposed_v1.json",
    "improved_policy_selected":
        improved_policy_selected,
    "independent_live_testing_required": True
}

(ROOT / "Configs/v3/frozen_recovery_policy.json").write_text(
    json.dumps(configuration, indent=4)
)

summary.to_csv(
    OUT / "policy_comparison.csv",
    index=False
)

print("\n===== POLICY COMPARISON =====")

print(summary[[
    "policy",
    "normal_rate",
    "fallback_rate",
    "unsafe",
    "withheld",
    "premature_rate",
    "cost",
    "feasible"
]].round(5).to_string(index=False))

print("\n===== FROZEN RESEARCH POLICY =====")

print(json.dumps(configuration, indent=4))

for path, previous in protected.items():

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == previous

verification = {
    "completed_implementation_step": 59,
    "validation_episodes": len(episodes),
    "independent_parent_episodes": 8,
    "evaluated_policy_configurations": len(policies),
    "cost_weight_settings": len(weight_settings),
    "feasible_candidates": len(feasible),
    "improved_policy_selected":
        improved_policy_selected,
    "selected_policy": selected_name,
    "diagnostic_policy": diagnostic_name,
    "original_normal_rate":
        float(original["normal_rate"]),
    "selected_normal_rate":
        float(selected_policy_result["normal_rate"]),
    "original_fallback_rate":
        float(original["fallback_rate"]),
    "selected_fallback_rate":
        float(selected_policy_result["fallback_rate"]),
    "original_unsafe_frames":
        int(original["unsafe"]),
    "selected_unsafe_frames":
        int(selected_policy_result["unsafe"]),
    "original_healthy_withheld":
        int(original["withheld"]),
    "selected_healthy_withheld":
        int(selected_policy_result["withheld"]),
    "original_model_preserved": True,
    "heldout_test_loaded": False,
    "independent_live_testing_required": True,
    "real_world_safety_certified": False,
    "all_implementation_checks_passed": True,
    "execution_seconds":
        time.perf_counter() - started
}

(OUT / "verification.json").write_text(
    json.dumps(verification, indent=4)
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 59 RECOVERY OPTIMIZATION COMPLETED")
print("=" * 65)
