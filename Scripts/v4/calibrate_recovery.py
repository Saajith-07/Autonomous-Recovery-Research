import sys
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss
)

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "Scripts/v3"))
sys.path.insert(0, str(ROOT / "Scripts/v4"))

from recurrence_memory import (
    observable_faults,
    build_features
)

from recurrence_hazard_features import (
    encode_features
)

from risk_calibration import apply_calibration

from recovery_supervisor import RecoverySupervisor

from fallback_aware_supervisor import (
    FallbackAwareSupervisor
)

OUT = ROOT / "Results/v4/recovery"

MODEL_PATH = (
    ROOT / "Models/v4/selected_predictor.joblib"
)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


training_report = json.loads(
    (
        ROOT /
        "Results/v4/training/verification.json"
    ).read_text()
)

assert training_report[
    "development_gate_passed"
]

assert sha256(MODEL_PATH) == training_report[
    "model_sha256"
]

checkpoint = joblib.load(MODEL_PATH)

selected = checkpoint["selected_candidate"]

variant = checkpoint["variant"]

print("===== SELECTED V4 PREDICTOR =====")

print(selected)
print("Feature configuration:", variant)

print("===== GROUPED PROBABILITY CALIBRATION =====")

data = pd.read_csv(
    ROOT /
    "Results/v4/training/validation_predictions.csv.gz"
)

p = data[selected].to_numpy()

y = data["target"].to_numpy()

groups = data[
    "parent_episode_id"
].to_numpy()

assert len(np.unique(groups)) == 8


def fit_platt(probability, target):

    clipped = np.clip(
        probability, 1e-6, 1 - 1e-6
    )

    logits = np.log(
        clipped / (1 - clipped)
    ).reshape(-1, 1)

    model = LogisticRegression(
        C=1.0,
        max_iter=200
    )

    model.fit(logits, target)

    return {
        "method": "platt",
        "coefficient":
            float(model.coef_[0, 0]),

        "intercept":
            float(model.intercept_[0])
    }


cross_fitted = np.full(
    len(data),
    np.nan
)

parent_calibrators = {}

splitter = GroupKFold(
    n_splits=4
)

for train_index, heldout_index in splitter.split(
    p, y, groups
):

    assert set(
        groups[train_index]
    ).isdisjoint(
        groups[heldout_index]
    )

    configuration = fit_platt(
        p[train_index],
        y[train_index]
    )

    cross_fitted[heldout_index] = apply_calibration(
        p[heldout_index],
        configuration
    )

    for parent in np.unique(
        groups[heldout_index]
    ):

        parent_calibrators[parent] = configuration

assert np.isfinite(cross_fitted).all()

raw_brier = brier_score_loss(y, p)

calibrated_brier = brier_score_loss(
    y,
    cross_fitted
)

use_calibration = (
    calibrated_brier < raw_brier
)

if use_calibration:

    final_calibration = fit_platt(
        p, y
    )

    selected_probability = cross_fitted

else:

    final_calibration = {
        "method": "identity"
    }

    selected_probability = p

    parent_calibrators = {
        parent: final_calibration
        for parent in np.unique(groups)
    }

calibration_path = (
    ROOT / "Models/v4/calibration.json"
)

calibration_path.write_text(
    json.dumps(
        final_calibration,
        indent=4
    )
)

calibration_results = {
    "selected_model": selected,

    "raw_average_precision":
        average_precision_score(y, p),

    "cross_fitted_average_precision":
        average_precision_score(y, cross_fitted),

    "raw_brier_score": raw_brier,

    "cross_fitted_brier_score":
        calibrated_brier,

    "selected_brier_score":
        brier_score_loss(
            y,
            selected_probability
        ),

    "raw_log_loss":
        log_loss(y, p),

    "selected_log_loss":
        log_loss(y, selected_probability),

    "selected_method":
        final_calibration["method"],

    "parent_episodes":
        len(np.unique(groups)),

    "independent_final_test_required": True
}

(OUT / "calibration_metrics.json").write_text(
    json.dumps(
        calibration_results,
        indent=4
    )
)

print(json.dumps(
    calibration_results,
    indent=4
))


print("===== PREPARING MATCHED VALIDATION REPLAY =====")

sources = [
    ROOT / "Datasets/processed/research_dataset/dataset_manifest.csv",

    ROOT / "Datasets/processed/v2_augmentation/augmentation_manifest.csv",

    ROOT / "Datasets/processed/v4/diverse_faults/dataset_manifest.csv"
]

tables = []

for source in sources:

    table = pd.read_csv(source)

    tables.append(
        table[
            table["split"] == "validation"
        ].copy()
    )

manifest = pd.concat(
    tables,
    ignore_index=True
)

assert not manifest["episode_id"].duplicated().any()

assert set(
    manifest["parent_episode_id"]
) == set(groups)

v1 = joblib.load(
    ROOT /
    "Models/proposed/history_aware_recurrence.joblib"
)["model"]

short = joblib.load(
    ROOT /
    "Models/baseline_prediction/gradient_boosting.joblib"
)["model"]

v3_calibration = json.loads(
    (
        ROOT /
        "Models/v3/calibration/proposed_v1.json"
    ).read_text()
)

v3_policy = json.loads(
    (
        ROOT /
        "Configs/v3/frozen_recovery_policy.json"
    ).read_text()
)["selected_policy"]["parameters"]

prepared = []

for number, entry in enumerate(
    manifest.to_dict("records"),
    start=1
):

    with np.load(
        ROOT / entry["observation_path"],
        allow_pickle=False
    ) as file:

        x = file["x"]

    with np.load(
        ROOT / entry["label_path"],
        allow_pickle=False
    ) as file:

        active = file[
            "failure_active"
        ].astype(bool)

        onset = file[
            "failure_onset"
        ].astype(bool)

    n = len(x)

    t = np.repeat(
        np.arange(59, n),
        3
    )

    sensors = np.tile(
        np.arange(3),
        n - 59
    )

    full = build_features(
        x, t, sensors,
        include_memory=True
    )

    short_features = full[:, :102]

    new_features = encode_features(
        x, t, sensors, variant
    )

    p_v1 = v1.predict_proba(
        full
    )[:, 1]

    p_short = short.predict_proba(
        short_features
    )[:, 1]

    p_v4 = checkpoint["model"].predict_proba(
        new_features
    )[:, 1]

    p_v3 = apply_calibration(
        p_v1,
        v3_calibration
    )

    p_v4 = apply_calibration(
        p_v4,
        parent_calibrators[
            entry["parent_episode_id"]
        ]
    )

    def expand(probability):

        risk = np.full(
            (n, 3),
            np.nan
        )

        risk[59:] = probability.reshape(
            -1, 3
        )

        return risk

    prepared.append({
        "episode_id":
            entry["episode_id"],

        "parent_episode_id":
            entry["parent_episode_id"],

        "scenario":
            entry["scenario"],

        "observed":
            observable_faults(x),

        "active": active,

        "onset": onset,

        "reference_short":
            expand(p_short),

        "reference_v1":
            expand(p_v1),

        "reference_v3":
            expand(p_v3),

        "v4":
            expand(p_v4)
    })

    if number % 20 == 0:

        print(
            "Prepared:",
            number,
            "/",
            len(manifest),
            flush=True
        )

print("[PASS] Matched validation observations prepared")


print("===== RECOVERY POLICY CANDIDATES =====")

candidates = {
    "reference_short": {
        "risk": "reference_short",
        "type": "fixed",
        "parameters": {
            "dwell_frames": 5,
            "risk_threshold": 0.3
        }
    },

    "reference_v1": {
        "risk": "reference_v1",
        "type": "fixed",
        "parameters": {
            "dwell_frames": 5,
            "risk_threshold": 0.2
        }
    },

    "reference_v3": {
        "risk": "reference_v3",
        "type": "fallback_aware",
        "parameters": v3_policy
    }
}

for threshold in [
    0.10, 0.15, 0.20,
    0.25, 0.30, 0.35
]:

    name = f"v4_fallback_{threshold:.2f}"

    candidates[name] = {
        "risk": "v4",
        "type": "fallback_aware",
        "parameters": {
            "dwell_frames": 5,

            "risk_threshold": threshold,

            "fallback_threshold":
                round(threshold + 0.10, 2),

            "fallback_dwell_frames": 10,

            "confirmation_frames": 3
        }
    }

for threshold in [0.20, 0.30]:

    candidates[
        f"v4_fixed_{threshold:.2f}"
    ] = {
        "risk": "v4",
        "type": "fixed",
        "parameters": {
            "dwell_frames": 5,
            "risk_threshold": threshold
        }
    }


def replay(episode, policy):

    if policy["type"] == "fixed":

        supervisor = RecoverySupervisor(
            **policy["parameters"]
        )

    else:

        supervisor = FallbackAwareSupervisor(
            **policy["parameters"]
        )

    active = episode["active"]

    onset = episode["onset"]

    observed = episode["observed"]

    risk = episode[policy["risk"]]

    n = len(active)

    unsafe = 0
    withheld = 0
    premature = 0
    evaluable = 0

    counts = {
        "normal": 0,
        "degraded": 0,
        "fallback": 0
    }

    for t in range(n):

        decision = supervisor.step(
            observed[t],
            risk[t]
        )

        quarantined = decision[
            "quarantined"
        ]

        restored = decision["restored"]

        assert not np.any(
            observed[t] & ~quarantined
        )

        unsafe += int(
            (active[t] & ~quarantined).sum()
        )

        withheld += int(
            (~active[t] & quarantined).sum()
        )

        counts[decision["mode"]] += 1

        if t + 20 < n:

            evaluable += int(restored.sum())

            recurrence = onset[
                t + 1:t + 21
            ].any(axis=0)

            premature += int(
                (restored & recurrence).sum()
            )

    return {
        "episode_id": episode["episode_id"],

        "parent_episode_id":
            episode["parent_episode_id"],

        "scenario": episode["scenario"],

        "frames": n,

        "unsafe": unsafe,

        "withheld": withheld,

        "premature": premature,

        "evaluable": evaluable,

        "normal_frames": counts["normal"],

        "fallback_frames": counts["fallback"]
    }


rows = []

for name, policy in candidates.items():

    for episode in prepared:

        result = replay(
            episode,
            policy
        )

        result["policy"] = name

        rows.append(result)

    print("[PASS] Evaluated:", name, flush=True)

episode_results = pd.DataFrame(rows)

episode_results.to_csv(
    OUT / "episode_recovery_results.csv",
    index=False
)

comparison = episode_results.groupby(
    "policy",
    as_index=False
)[[
    "frames",
    "unsafe",
    "withheld",
    "premature",
    "evaluable",
    "normal_frames",
    "fallback_frames"
]].sum()

comparison["normal_rate"] = (
    comparison["normal_frames"]
    / comparison["frames"]
)

comparison["fallback_rate"] = (
    comparison["fallback_frames"]
    / comparison["frames"]
)

comparison["premature_rate"] = (
    comparison["premature"]
    / comparison["evaluable"].replace(0, np.nan)
)

comparison["cost"] = (
    5 * comparison["unsafe"]
    + 20 * comparison["premature"]
    + 0.1 * comparison["withheld"]
)


print("===== MULTI-OBJECTIVE DEVELOPMENT SELECTION =====")

reference = comparison[
    comparison["policy"] == "reference_v3"
].iloc[0]

new = comparison["policy"].str.startswith(
    "v4_"
)

comparison["feasible"] = (
    new

    & (
        comparison["unsafe"]
        <= reference["unsafe"]
    )

    & (
        comparison["withheld"]
        <= reference["withheld"]
    )

    & (
        comparison["fallback_rate"]
        <= reference["fallback_rate"]
    )

    & (
        comparison["normal_rate"]
        >= reference["normal_rate"] - 0.01
    )

    & (
        comparison["premature_rate"]
        <= reference["premature_rate"] + 0.02
    )

    & (
        comparison["cost"]
        <= reference["cost"]
    )
)

comparison = comparison.sort_values(
    "cost"
)

comparison.to_csv(
    OUT / "policy_comparison.csv",
    index=False
)

print(
    comparison.round(4).to_string(
        index=False
    )
)

feasible = comparison[
    comparison["feasible"]
]

if len(feasible):

    chosen = feasible.iloc[0]

    gate = True

else:

    chosen = comparison[new].iloc[0] if new.index.equals(comparison.index) else comparison[
        comparison["policy"].str.startswith("v4_")
    ].iloc[0]

    gate = False

name = str(chosen["policy"])

frozen = {
    "predictor": selected,

    "predictor_sha256": sha256(MODEL_PATH),

    "calibrator":
        "Models/v4/calibration.json",

    "calibrator_sha256":
        sha256(calibration_path),

    "experimental_policy": name,

    "configuration": candidates[name],

    "development_recovery_gate_passed": gate,

    "selection_split": "grouped_validation",

    "independent_test_required": True,

    "deployment_approved": False,

    "cost_weights": [5, 20, 0.1]
}

(
    ROOT /
    "Configs/v4/frozen_recovery_policy.json"
).write_text(
    json.dumps(
        frozen,
        indent=4
    )
)

report = {
    "completed_implementation_step": 71,

    "selected_predictor": selected,

    "calibration_method":
        final_calibration["method"],

    "validation_episodes": len(prepared),

    "evaluated_policy_configurations":
        len(candidates),

    "feasible_v4_configurations":
        len(feasible),

    "selected_experimental_policy": name,

    "development_recovery_gate_passed": gate,

    "reference_fallback_rate":
        float(reference["fallback_rate"]),

    "selected_fallback_rate":
        float(chosen["fallback_rate"]),

    "reference_unsafe_frames":
        int(reference["unsafe"]),

    "selected_unsafe_frames":
        int(chosen["unsafe"]),

    "reference_healthy_withheld":
        int(reference["withheld"]),

    "selected_healthy_withheld":
        int(chosen["withheld"]),

    "previous_tests_loaded": False,

    "new_independent_test_required": True,

    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

if gate:

    print("[PASS] V4 recovery development gate satisfied")

else:

    print(
        "[INFO] V4 predictor retained for independent "
        "comparison; recovery superiority not established."
    )

print("STEP 71 COMPLETED SUCCESSFULLY")
