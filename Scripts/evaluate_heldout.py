import ast
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix
)

from recurrence_memory import (
    observable_faults,
    build_features
)

from recovery_supervisor import RecoverySupervisor

HORIZON = 20

OUT = Path("Results/final_evaluation")
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("FROZEN MODEL HELD-OUT EVALUATION")
print("=" * 65)

# Reuse only definitions from our existing local scripts,
# without executing model training or validation tuning.

def load_definition(path, name):

    tree = ast.parse(Path(path).read_text())

    node = next(
        item for item in tree.body
        if isinstance(
            item,
            (ast.FunctionDef, ast.ClassDef)
        )
        and item.name == name
    )

    module = ast.Module(
        body=[node],
        type_ignores=[]
    )

    exec(
        compile(module, str(path), "exec"),
        globals()
    )

load_definition(
    "Scripts/train_prediction_baselines.py",
    "StandardLSTM"
)

load_definition(
    "Scripts/validate_recovery_framework.py",
    "replay"
)

artifacts = (
    list(Path("Models/baseline_prediction").glob("*"))
    + list(Path("Models/proposed").glob("*.joblib"))
    + [
        Path("Configs/recovery_policy.json"),
        Path(
            "Datasets/processed/research_dataset/"
            "training_scaler.json"
        )
    ]
)

hashes = {
    str(path): hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    for path in artifacts
    if path.is_file()
}

with (OUT / "frozen_artifact_hashes.json").open("w") as file:

    json.dump(hashes, file, indent=4)

print("[PASS] Model artifacts and thresholds frozen")

with open(
    "Models/baseline_prediction/class_prior.json"
) as file:

    prior = json.load(file)

models = {
    name: joblib.load(
        "Models/baseline_prediction/" + name + ".joblib"
    )
    for name in [
        "snapshot_logistic",
        "history_logistic",
        "gradient_boosting"
    ]
}

models["history_aware_recurrence"] = joblib.load(
    "Models/proposed/history_aware_recurrence.joblib"
)

with open("Configs/recovery_policy.json") as file:

    policies = json.load(file)["policies"]

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

lstms = {}

for seed in [42, 43, 44]:

    checkpoint = torch.load(
        "Models/baseline_prediction/"
        "standard_lstm_" + str(seed) + ".pt",
        map_location="cpu",
        weights_only=True
    )

    network = StandardLSTM()

    network.load_state_dict(
        checkpoint["model_state_dict"]
    )

    network = network.to(device).eval()

    lstms[seed] = (
        network,
        checkpoint["threshold"]
    )

manifest = pd.read_csv(
    "Datasets/processed/research_dataset/"
    "dataset_manifest.csv"
)

test = manifest[
    manifest["split"].str.startswith("test")
]

assert len(test) == 130

print("Held-out derived episodes:", len(test))

def predict_lstm(network, x, t, s):

    flat = x.reshape(len(x), 15)

    output = []

    with torch.no_grad():

        for start in range(0, len(t), 512):

            ti = t[start:start + 512]
            si = s[start:start + 512]

            frames = (
                ti[:, None]
                + np.arange(-59, 1)[None, :]
            )

            history = flat[frames]

            identity = np.eye(
                3, dtype=np.float32
            )[si]

            identity = np.repeat(
                identity[:, None, :],
                60,
                axis=1
            )

            batch = np.concatenate(
                [history, identity],
                axis=-1
            ).astype(np.float32)

            probability = torch.sigmoid(
                network(
                    torch.as_tensor(
                        batch, device=device
                    )
                )
            )

            output.append(
                probability.cpu().numpy()
            )

    return np.concatenate(output)

prediction_rows = []
recovery_rows = []

for index, entry in enumerate(
    test.to_dict("records"), 1
):

    with np.load(
        entry["observation_path"],
        allow_pickle=False
    ) as file:

        x = file["x"]

    with np.load(
        entry["label_path"],
        allow_pickle=False
    ) as file:

        target = file["recurrence_target"]
        active = file["failure_active"]
        onset = file["failure_onset"]

    n = len(x)

    t = np.repeat(
        np.arange(59, n), 3
    )

    s = np.tile(
        np.arange(3), n - 59
    )

    short = build_features(
        x, t, s, include_memory=False
    )

    extended = build_features(
        x, t, s, include_memory=True
    )

    valid = target[t, s] >= 0

    y = target[t[valid], s[valid]]

    short_probability = models[
        "gradient_boosting"
    ]["model"].predict_proba(short)[:, 1]

    proposed_probability = models[
        "history_aware_recurrence"
    ]["model"].predict_proba(extended)[:, 1]

    if len(y):

        predictions = {
            "class_prior": (
                np.full(len(y), prior["probability"]),
                prior["threshold"]
            ),

            "snapshot_logistic": (
                models["snapshot_logistic"]["model"]
                .predict_proba(short[valid, :18])[:, 1],
                models["snapshot_logistic"]["threshold"]
            ),

            "history_logistic": (
                models["history_logistic"]["model"]
                .predict_proba(short[valid])[:, 1],
                models["history_logistic"]["threshold"]
            ),

            "gradient_boosting": (
                short_probability[valid],
                models["gradient_boosting"]["threshold"]
            ),

            "history_aware_recurrence": (
                proposed_probability[valid],
                models[
                    "history_aware_recurrence"
                ]["threshold"]
            )
        }

        for seed, (network, threshold) in lstms.items():

            predictions[
                "standard_lstm_" + str(seed)
            ] = (
                predict_lstm(
                    network,
                    x,
                    t[valid],
                    s[valid]
                ),
                threshold
            )

        for name, (p, threshold) in predictions.items():

            prediction_rows.append(pd.DataFrame({
                "model": name,
                "split": entry["split"],
                "episode_id": entry["episode_id"],
                "parent_episode_id":
                    entry["parent_episode_id"],
                "scenario": entry["scenario"],
                "frame_index": t[valid],
                "sensor_index": s[valid],
                "target": y,
                "probability": p,
                "threshold": threshold,
                "prediction": (
                    p >= threshold
                ).astype(int)
            }))

    short_risk = np.full(
        (n, 3), np.nan
    )

    proposed_risk = np.full(
        (n, 3), np.nan
    )

    short_risk[t, s] = short_probability
    proposed_risk[t, s] = proposed_probability

    future = np.zeros_like(
        active, dtype=bool
    )

    for offset in range(1, HORIZON + 1):

        future[:-offset] |= onset[offset:]

    episode = {
        "episode_id": entry["episode_id"],
        "parent_episode_id": entry["parent_episode_id"],
        "scenario": entry["scenario"],
        "faults": observable_faults(x),
        "active": active,
        "future": future,
        "short_risks": short_risk,
        "proposed_risks": proposed_risk
    }

    for name, policy in policies.items():

        result = replay(
            episode,
            name,
            policy["dwell_frames"],
            policy["risk_threshold"]
        )

        result["split"] = entry["split"]

        recovery_rows.append(result)

    if index % 10 == 0:

        print(
            "[PASS] Test episodes:",
            index, "/", len(test),
            flush=True
        )

predictions = pd.concat(
    prediction_rows,
    ignore_index=True
)

assert len(predictions) == 112336 * 8

predictions.to_csv(
    OUT / "heldout_predictions.csv.gz",
    index=False,
    compression="gzip"
)

metrics = []

for (split, model), group in predictions.groupby(
    ["split", "model"]
):

    y = group["target"]
    p = group["probability"]
    pred = group["prediction"]

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    metrics.append({
        "split": split,
        "model": model,
        "samples": len(group),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "recall": recall_score(
            y, pred, zero_division=0
        ),
        "f1": f1_score(
            y, pred, zero_division=0
        ),
        "average_precision":
            average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "brier_score": brier_score_loss(y, p),
        "false_positive_rate":
            fp / max(fp + tn, 1)
    })

metric_df = pd.DataFrame(metrics)

metric_df.to_csv(
    OUT / "heldout_prediction_metrics.csv",
    index=False
)

recovery = pd.DataFrame(recovery_rows)

assert len(recovery) == 130 * 5

recovery.to_csv(
    OUT / "heldout_recovery_episodes.csv",
    index=False
)

fields = [
    "unsafe_trusted_sensor_frames",
    "healthy_withheld_sensor_frames",
    "evaluable_restorations",
    "premature_restorations",
    "controller_mode_switches",
    "normal_frames",
    "degraded_frames",
    "fallback_frames",
    "cost"
]

recovery_summary = recovery.groupby(
    ["split", "policy"]
)[fields].sum().reset_index()

recovery_summary["premature_restoration_rate"] = (
    recovery_summary["premature_restorations"]
    / recovery_summary["evaluable_restorations"]
    .replace(0, np.nan)
)

recovery_summary["normal_operation_rate"] = (
    recovery_summary["normal_frames"]
    / (
        recovery_summary["normal_frames"]
        + recovery_summary["degraded_frames"]
        + recovery_summary["fallback_frames"]
    )
)

recovery_summary.to_csv(
    OUT / "heldout_recovery_summary.csv",
    index=False
)

for path, digest in hashes.items():

    assert hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest() == digest

print("\n===== HELD-OUT PREDICTION RESULTS =====")

print(metric_df.round(4).to_string(index=False))

print("\n===== HELD-OUT RECOVERY RESULTS =====")

print(
    recovery_summary.round(4).to_string(index=False)
)

print("\n[PASS] All 112,336 eligible test samples evaluated")
print("[PASS] All eight prediction model runs evaluated")
print("[PASS] All five recovery policies evaluated")
print("[PASS] Frozen model artifacts unchanged")

print("\nHELD-OUT EVALUATION COMPLETED")
