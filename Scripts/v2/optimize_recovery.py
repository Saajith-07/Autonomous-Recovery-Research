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

OUT = ROOT / "Results/v2/multiobjective"

MODELS = {
    "original": ROOT / "Models/proposed/history_aware_recurrence.joblib",
    "short": ROOT / "Models/baseline_prediction/gradient_boosting.joblib",
    "v2": ROOT / "Models/v2/robust_predictor.joblib"
}

CONFIG = ROOT / "Configs/recovery_policy.json"

protected = list(MODELS.values()) + [CONFIG]

hashes = {
    str(path): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in protected
}

checkpoints = {
    name: joblib.load(path)
    for name, path in MODELS.items()
}

reference_policy = json.loads(
    CONFIG.read_text()
)["policies"]

original_manifest = pd.read_csv(
    "Datasets/processed/research_dataset/dataset_manifest.csv"
)

augmented_manifest = pd.read_csv(
    "Datasets/processed/v2_augmentation/augmentation_manifest.csv"
)

original = original_manifest[
    original_manifest.split == "validation"
].copy()

augmented = augmented_manifest[
    augmented_manifest.split == "validation"
].copy()

original["stratum"] = "original"

augmented["stratum"] = np.where(
    augmented.scenario == "alternating_regimes",
    "development_shift",
    "augmented"
)

manifest = pd.concat(
    [original, augmented], ignore_index=True
)

assert len(original) == 48
assert len(augmented) == 32
assert len(manifest) == 80
assert manifest["split"].eq("validation").all()

print("===== MATCHED VALIDATION EPISODES =====")

episodes = []

for i, row in enumerate(
    manifest.to_dict("records"), 1
):

    with np.load(
        row["observation_path"],
        allow_pickle=False
    ) as file:
        x = file["x"]

    n = len(x)

    t = np.repeat(np.arange(59, n), 3)
    s = np.tile(np.arange(3), n - 59)

    full = build_features(
        x, t, s, include_memory=True
    )

    short = build_features(
        x, t, s, include_memory=False
    )

    risks = {}

    for name, checkpoint in checkpoints.items():

        memory = checkpoint.get(
            "include_memory",
            name != "short"
        )

        features = full if memory else short

        probability = checkpoint["model"].predict_proba(
            features
        )[:, 1]

        risk = np.full((n, 3), np.nan)
        risk[t, s] = probability

        risks[name] = risk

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
        "stratum": row["stratum"],
        "faults": observable_faults(x),
        "active": active,
        "future": future,
        "risks": risks
    })

    if i % 10 == 0:
        print("Prepared:", i, "/ 80", flush=True)

def replay(episode, config):

    cls = (
        AdaptiveRecoverySupervisor
        if config["supervisor"] == "adaptive"
        else RecoverySupervisor
    )

    supervisor = cls(**config["parameters"])

    faults = episode["faults"]

    risk = episode["risks"][config["predictor"]]

    q = np.zeros_like(faults)
    restored = np.zeros_like(faults)

    for t in range(len(faults)):

        decision = supervisor.step(faults[t], risk[t])

        q[t] = decision["quarantined"]
        restored[t] = decision["restored"]

    assert not np.any(faults & ~q)

    active = episode["active"]

    restored[-20:] = False

    modes = q.sum(axis=1)

    return {
        "policy": config["name"],
        "episode_id": episode["episode_id"],
        "parent_episode_id": episode["parent_episode_id"],
        "stratum": episode["stratum"],
        "unsafe": int((active & ~q).sum()),
        "withheld": int((~active & q).sum()),
        "restorations": int(restored.sum()),
        "premature": int(
            (restored & (active | episode["future"])).sum()
        ),
        "normal": int((modes == 0).sum()),
        "degraded": int((modes == 1).sum()),
        "fallback": int((modes >= 2).sum()),
        "frames": len(faults),
        "switches": int(
            (modes[1:] != modes[:-1]).sum()
        )
    }

def aggregate(frame):

    keys = [
        "unsafe", "withheld", "restorations",
        "premature", "normal", "degraded",
        "fallback", "frames", "switches"
    ]

    result = {
        key: int(frame[key].sum())
        for key in keys
    }

    result["normal_rate"] = (
        result["normal"] / result["frames"]
    )

    result["premature_rate"] = (
        result["premature"]
        / max(result["restorations"], 1)
    )

    return result

configs = [
    {
        "name": "original",
        "predictor": "original",
        "supervisor": "fixed",
        "parameters": reference_policy["proposed_risk_aware"]
    },
    {
        "name": "short_history",
        "predictor": "short",
        "supervisor": "fixed",
        "parameters": reference_policy["short_history_predictive"]
    }
]

for dwell, threshold in itertools.product(
    [5, 10],
    [0.10, 0.20, 0.30, 0.40, 0.50]
):

    configs.append({
        "name": f"v2_fixed_{dwell}_{threshold:.2f}",
        "predictor": "v2",
        "supervisor": "fixed",
        "parameters": {
            "dwell_frames": dwell,
            "risk_threshold": threshold
        }
    })

for maximum, ramp in itertools.product(
    [0.30, 0.40, 0.50],
    [20, 50]
):

    configs.append({
        "name": f"v2_adaptive_{maximum:.2f}_{ramp}",
        "predictor": "v2",
        "supervisor": "adaptive",
        "parameters": {
            "dwell_frames": 5,
            "initial_threshold": 0.20,
            "maximum_threshold": maximum,
            "ramp_frames": ramp,
            "confirmation_frames": 2
        }
    })

WEIGHTS = {
    "original_weights": (5, 20, 0.1),
    "high_unsafe_penalty": (10, 20, 0.1),
    "high_recurrence_penalty": (5, 40, 0.1),
    "low_recurrence_penalty": (5, 10, 0.1),
    "high_availability_penalty": (5, 20, 0.2),
    "low_availability_penalty": (5, 20, 0.05),
    "availability_priority": (1, 5, 0.3)
}

def cost(metrics, weights):

    unsafe, recurrence, availability = weights

    return (
        unsafe * metrics["unsafe"]
        + recurrence * metrics["premature"]
        + availability * metrics["withheld"]
    )

all_rows = []
all_metrics = {}
strata = {}

print("===== MULTI-OBJECTIVE POLICY EVALUATION =====")

for i, config in enumerate(configs, 1):

    rows = [
        replay(episode, config)
        for episode in episodes
    ]

    all_rows.extend(rows)

    frame = pd.DataFrame(rows)

    result = aggregate(frame)

    name = config["name"]

    all_metrics[name] = result

    strata[name] = {
        stratum: aggregate(group)
        for stratum, group in frame.groupby("stratum")
    }

    print(
        i, "/", len(configs),
        name,
        "| Availability:",
        round(result["normal_rate"], 4),
        "| Unsafe:", result["unsafe"],
        "| Premature rate:",
        round(result["premature_rate"], 4),
        flush=True
    )

assert strata["original"]["original"]["unsafe"] == 49
assert strata["original"]["original"]["normal"] == 37438

print("[PASS] Original validation evidence reproduced")

reference = all_metrics["original"]
short_reference = all_metrics["short_history"]

comparison = []
sensitivity = []

for name, metrics in all_metrics.items():

    ratios = []

    for label, weights in WEIGHTS.items():

        value = cost(metrics, weights)

        original_cost = cost(reference, weights)

        short_cost = cost(short_reference, weights)

        ratio = value / max(original_cost, 1e-12)

        ratios.append(ratio)

        sensitivity.append({
            "policy": name,
            "weight_setting": label,
            "unsafe_weight": weights[0],
            "recurrence_weight": weights[1],
            "withholding_weight": weights[2],
            "cost": value,
            "original_cost": original_cost,
            "short_history_cost": short_cost,
            "ratio_to_original": ratio
        })

    safe_across_strata = all(
        group["unsafe"] <= strata["original"][stratum]["unsafe"]
        and group["premature_rate"]
        <= strata["original"][stratum]["premature_rate"]
        for stratum, group in strata[name].items()
    )

    feasible = bool(
        safe_across_strata
        and metrics["normal_rate"] > reference["normal_rate"]
        and metrics["withheld"] < reference["withheld"]
        and metrics["premature"] <= short_reference["premature"]
        and max(ratios) <= 1.0 + 1e-9
    )

    comparison.append({
        "policy": name,
        **metrics,
        "standard_cost": cost(
            metrics, WEIGHTS["original_weights"]
        ),
        "worst_cost_ratio": max(ratios),
        "mean_cost_ratio": float(np.mean(ratios)),
        "safe_across_strata": safe_across_strata,
        "feasible": feasible
    })

table = pd.DataFrame(comparison)

objectives = table[[
    "unsafe", "premature", "withheld", "worst_cost_ratio"
]].to_numpy()

objectives = np.column_stack([
    objectives,
    -table["normal_rate"].to_numpy()
])

pareto = []

for i, current in enumerate(objectives):

    dominated = np.any(
        np.all(objectives <= current, axis=1)
        & np.any(objectives < current, axis=1)
    )

    pareto.append(not dominated)

table["pareto_optimal"] = pareto

eligible = table[
    table["feasible"]
    & table["policy"].str.startswith("v2_")
].copy()

if not eligible.empty:

    selected = eligible.sort_values(
        [
            "worst_cost_ratio",
            "normal_rate",
            "mean_cost_ratio"
        ],
        ascending=[True, False, True]
    ).iloc[0]

    improved = True

else:

    selected = table[
        table.policy == "original"
    ].iloc[0]

    improved = False

chosen = next(
    item for item in configs
    if item["name"] == selected["policy"]
)

model_name = chosen["predictor"]

checkpoint = checkpoints[model_name]

frozen = {
    **chosen,
    "checkpoint_path": str(
        MODELS[model_name].relative_to(ROOT)
    ),
    "checkpoint_sha256": hashes[str(MODELS[model_name])],
    "include_memory": bool(
        checkpoint.get(
            "include_memory", model_name != "short"
        )
    ),
    "selection_split": "validation",
    "weight_settings": WEIGHTS,
    "improved_policy_selected": improved,
    "new_independent_test_required": True
}

pd.DataFrame(all_rows).to_csv(
    OUT / "episode_metrics.csv", index=False
)

pd.DataFrame(sensitivity).to_csv(
    OUT / "cost_sensitivity.csv", index=False
)

table.to_csv(
    OUT / "policy_comparison.csv", index=False
)

table[table["pareto_optimal"]].to_csv(
    OUT / "pareto_frontier.csv", index=False
)

stratum_rows = [
    {
        "policy": name,
        "stratum": stratum,
        **metrics
    }
    for name, groups in strata.items()
    for stratum, metrics in groups.items()
]

pd.DataFrame(stratum_rows).to_csv(
    OUT / "stratum_metrics.csv", index=False
)

(ROOT / "Configs/v2/frozen_recovery_policy.json").write_text(
    json.dumps(frozen, indent=2)
)

for path in protected:

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == hashes[str(path)]

report = {
    "validation_episodes": len(episodes),
    "independent_parent_episodes": int(
        manifest.parent_episode_id.nunique()
    ),
    "policy_configurations": len(configs),
    "weight_configurations": len(WEIGHTS),
    "pareto_policies": int(table.pareto_optimal.sum()),
    "feasible_v2_policies": len(eligible),
    "selected_policy": chosen["name"],
    "improved_policy_selected": improved,
    "original_availability": reference["normal_rate"],
    "selected_availability": float(selected["normal_rate"]),
    "original_unsafe_frames": reference["unsafe"],
    "selected_unsafe_frames": int(selected["unsafe"]),
    "original_withheld_frames": reference["withheld"],
    "selected_withheld_frames": int(selected["withheld"]),
    "worst_cost_ratio": float(selected["worst_cost_ratio"]),
    "original_artifacts_unchanged": True,
    "test_data_loaded": False,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=2)
)

print("===== POLICY COMPARISON =====")

print(table[[
    "policy", "normal_rate",
    "unsafe", "premature_rate",
    "withheld", "worst_cost_ratio",
    "feasible", "pareto_optimal"
]].to_string(index=False))

print("===== FROZEN POLICY =====")

print(json.dumps(frozen, indent=2))

print("===== FINAL VERIFICATION =====")

print(json.dumps(report, indent=2))

if not improved:
    print(
        "No V2 policy satisfied all constraints. "
        "Original recovery policy retained."
    )

print("STEP 45 IMPLEMENTATION CHECKS PASSED")
