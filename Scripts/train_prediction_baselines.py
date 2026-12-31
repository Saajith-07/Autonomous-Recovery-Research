import json
import copy
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve
)

ROOT = Path.cwd()

DATA = ROOT / "Datasets/processed/research_dataset"
MODELS = ROOT / "Models/baseline_prediction"
RESULTS = ROOT / "Results/baseline_prediction"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

HISTORY = 60
BATCH_SIZE = 512
EPOCHS = 8
PATIENCE = 3

torch.set_num_threads(4)

assert torch.cuda.is_available(), "CUDA unavailable"

DEVICE = torch.device("cuda:0")

print("=" * 65)
print("BASELINE PREDICTION MODEL TRAINING")
print("=" * 65)

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

def load_split(split):

    assert split in ["train", "validation"]

    subset = manifest[
        manifest["split"] == split
    ]

    episodes = []
    indices = []
    targets = []

    for episode_index, entry in enumerate(
        subset.to_dict("records")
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

        assert x.shape == (1200, 3, 5)

        assert np.isfinite(x).all()

        episodes.append(
            x.reshape(1200, 15)
        )

        time_index, sensor_index = np.where(
            target >= 0
        )

        assert (time_index >= HISTORY - 1).all()

        indices.append(
            np.column_stack([
                np.full(
                    len(time_index),
                    episode_index
                ),
                time_index,
                sensor_index
            ])
        )

        targets.append(
            target[time_index, sensor_index]
        )

    return {
        "episodes": np.stack(episodes).astype(np.float32),
        "indices": np.concatenate(indices).astype(np.int64),
        "targets": np.concatenate(targets).astype(np.int64),
        "episode_ids": subset["episode_id"].tolist()
    }

train = load_split("train")
validation = load_split("validation")

assert len(train["targets"]) == 63537
assert len(validation["targets"]) == 42593

assert not set(train["episode_ids"]).intersection(
    validation["episode_ids"]
)

print("\n===== DATA LOADING =====")

for name, data in [
    ("Training", train),
    ("Validation", validation)
]:

    print(
        name,
        "| Samples:", len(data["targets"]),
        "| Positive:", int(data["targets"].sum()),
        "| Negative:", int(
            len(data["targets"]) - data["targets"].sum()
        )
    )

print("[PASS] Test datasets have not been loaded")

def build_tabular_features(data, use_history):

    episodes = data["episodes"]
    indices = data["indices"]

    output = []

    for start in range(0, len(indices), 2048):

        idx = indices[start:start + 2048]

        ep = idx[:, 0]
        time = idx[:, 1]
        sensor = idx[:, 2]

        current = episodes[ep, time]

        sensor_identity = np.eye(
            3, dtype=np.float32
        )[sensor]

        features = [current, sensor_identity]

        if use_history:

            frame_index = (
                time[:, None]
                + np.arange(-HISTORY + 1, 1)[None, :]
            )

            historical = episodes[
                ep[:, None], frame_index
            ]

            recent = historical[:, -10:, :]

            received_history = historical[
                :, :, [0, 5, 10]
            ]

            missing = received_history < 0.5

            transitions = np.sum(
                received_history[:, 1:]
                != received_history[:, :-1],
                axis=1
            )

            age = np.where(
                missing.any(axis=1),
                np.argmax(
                    missing[:, ::-1, :],
                    axis=1
                ),
                HISTORY
            )

            features.extend([
                historical.mean(axis=1),
                historical.std(axis=1),
                historical.min(axis=1),
                historical.max(axis=1),
                recent.mean(axis=1),
                missing.mean(axis=1),
                transitions,
                age
            ])

        output.append(
            np.concatenate(
                features, axis=1
            ).astype(np.float32)
        )

    return np.concatenate(output)

y_train = train["targets"]
y_val = validation["targets"]

metric_records = []

def select_threshold(y, probabilities):

    precision, recall, thresholds = (
        precision_recall_curve(y, probabilities)
    )

    assert len(thresholds) > 0

    scores = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-12
        )
    )

    best = int(np.argmax(scores))

    return float(thresholds[best])

def evaluate(name, probabilities, seed=None):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    assert len(probabilities) == len(y_val)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    threshold = select_threshold(
        y_val, probabilities
    )

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predicted,
        labels=[0, 1]
    ).ravel()

    record = {
        "model": name,
        "seed": seed,
        "split": "validation",
        "threshold": threshold,
        "accuracy": float(
            accuracy_score(y_val, predicted)
        ),
        "precision": float(
            precision_score(
                y_val, predicted,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_val, predicted,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_val, predicted,
                zero_division=0
            )
        ),
        "pr_auc_ap": float(
            average_precision_score(
                y_val, probabilities
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_val, probabilities
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y_val, probabilities
            )
        ),
        "false_positive_rate": float(
            fp / max(fp + tn, 1)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

    metric_records.append(record)

    suffix = (
        name if seed is None
        else name + "_" + str(seed)
    )

    np.savez_compressed(
        RESULTS / (suffix + "_validation_predictions.npz"),
        probabilities=probabilities,
        predicted=predicted,
        target=y_val,
        indices=validation["indices"],
        episode_ids=np.asarray(
            validation["episode_ids"]
        )
    )

    print("\n===== VALIDATION:", suffix, "=====")

    print(json.dumps(record, indent=4))

    return record

print("\n===== CLASS-PRIOR BASELINE =====")

prior = float(y_train.mean())

record = evaluate(
    "class_prior",
    np.full(len(y_val), prior)
)

with (MODELS / "class_prior.json").open("w") as file:

    json.dump({
        "probability": prior,
        "threshold": record["threshold"]
    }, file, indent=4)

print("\n===== SNAPSHOT LOGISTIC REGRESSION =====")

snapshot_train = build_tabular_features(
    train, False
)

snapshot_val = build_tabular_features(
    validation, False
)

snapshot_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        random_state=42
    )
)

snapshot_model.fit(
    snapshot_train, y_train
)

record = evaluate(
    "snapshot_logistic",
    snapshot_model.predict_proba(
        snapshot_val
    )[:, 1]
)

joblib.dump({
    "model": snapshot_model,
    "threshold": record["threshold"],
    "use_history": False
}, MODELS / "snapshot_logistic.joblib")

print("\n===== HISTORY-BASED LOGISTIC REGRESSION =====")

history_train = build_tabular_features(
    train, True
)

history_val = build_tabular_features(
    validation, True
)

history_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        random_state=42
    )
)

history_model.fit(
    history_train, y_train
)

record = evaluate(
    "history_logistic",
    history_model.predict_proba(
        history_val
    )[:, 1]
)

joblib.dump({
    "model": history_model,
    "threshold": record["threshold"],
    "use_history": True
}, MODELS / "history_logistic.joblib")

print("\n===== GRADIENT BOOSTING BASELINE =====")

gradient_model = HistGradientBoostingClassifier(
    max_iter=150,
    learning_rate=0.05,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42
)

gradient_model.fit(
    history_train, y_train
)

record = evaluate(
    "gradient_boosting",
    gradient_model.predict_proba(
        history_val
    )[:, 1]
)

joblib.dump({
    "model": gradient_model,
    "threshold": record["threshold"],
    "use_history": True
}, MODELS / "gradient_boosting.joblib")

print("\n===== STANDARD LSTM BASELINE =====")

class StandardLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=18,
            hidden_size=32,
            num_layers=1,
            batch_first=True
        )

        self.classifier = nn.Linear(32, 1)

    def forward(self, x):

        sequence, _ = self.lstm(x)

        return self.classifier(
            sequence[:, -1]
        ).squeeze(-1)

def gpu_data(data):

    return {
        "episodes": torch.as_tensor(
            data["episodes"],
            device=DEVICE
        ),
        "indices": torch.as_tensor(
            data["indices"],
            device=DEVICE
        ),
        "targets": torch.as_tensor(
            data["targets"],
            dtype=torch.float32,
            device=DEVICE
        )
    }

train_gpu = gpu_data(train)
val_gpu = gpu_data(validation)

offset = torch.arange(
    -HISTORY + 1, 1,
    device=DEVICE
)

def get_batch(data, selection):

    indices = data["indices"][selection]

    ep = indices[:, 0]
    time = indices[:, 1]
    sensor = indices[:, 2]

    frames = time[:, None] + offset[None, :]

    historical = data["episodes"][
        ep[:, None], frames
    ]

    identity = torch.nn.functional.one_hot(
        sensor,
        num_classes=3
    ).float()

    identity = identity[:, None, :].expand(
        -1, HISTORY, -1
    )

    x = torch.cat(
        [historical, identity],
        dim=-1
    )

    return x, data["targets"][selection]

def predict_lstm(model, data):

    model.eval()

    result = []

    with torch.no_grad():

        for start in range(
            0, len(data["targets"]), BATCH_SIZE
        ):

            selection = torch.arange(
                start,
                min(
                    start + BATCH_SIZE,
                    len(data["targets"])
                ),
                device=DEVICE
            )

            x, _ = get_batch(data, selection)

            probabilities = torch.sigmoid(
                model(x)
            )

            result.append(
                probabilities.cpu().numpy()
            )

    return np.concatenate(result)

training_history = []

for seed in [42, 43, 44]:

    print("\nLSTM training seed:", seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.cuda.reset_peak_memory_stats()

    model = StandardLSTM().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    loss_function = nn.BCEWithLogitsLoss()

    best_ap = -1.0
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, EPOCHS + 1):

        model.train()

        order = torch.randperm(
            len(train_gpu["targets"]),
            device=DEVICE
        )

        total_loss = 0.0

        for start in range(
            0, len(order), BATCH_SIZE
        ):

            selection = order[start:start + BATCH_SIZE]

            x, y = get_batch(
                train_gpu, selection
            )

            optimizer.zero_grad(set_to_none=True)

            loss = loss_function(
                model(x), y
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            total_loss += (
                loss.item() * len(selection)
            )

        mean_loss = total_loss / len(order)

        probabilities = predict_lstm(
            model, val_gpu
        )

        ap = average_precision_score(
            y_val, probabilities
        )

        training_history.append({
            "seed": seed,
            "epoch": epoch,
            "training_loss": mean_loss,
            "validation_average_precision": float(ap)
        })

        print(
            "Seed:", seed,
            "| Epoch:", epoch,
            "| Loss:", round(mean_loss, 6),
            "| Val AP:", round(ap, 6),
            flush=True
        )

        if ap > best_ap + 1e-5:

            best_ap = ap

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch
            wait = 0

        else:

            wait += 1

            if wait >= PATIENCE:

                print("Early stopping")
                break

    assert best_state is not None

    model.load_state_dict(best_state)

    probabilities = predict_lstm(
        model, val_gpu
    )

    record = evaluate(
        "standard_lstm",
        probabilities,
        seed
    )

    torch.save({
        "model_state_dict": {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
        },
        "seed": seed,
        "best_epoch": best_epoch,
        "threshold": record["threshold"],
        "history_window": HISTORY,
        "input_size": 18,
        "hidden_size": 32
    }, MODELS / (
        "standard_lstm_" + str(seed) + ".pt"
    ))

    print(
        "Peak GPU memory (MB):",
        round(
            torch.cuda.max_memory_allocated()
            / 1024**2,
            2
        )
    )

    del model, optimizer, best_state

    torch.cuda.empty_cache()

pd.DataFrame(training_history).to_csv(
    RESULTS / "lstm_training_history.csv",
    index=False
)

metrics = pd.DataFrame(metric_records)

metrics.to_csv(
    RESULTS / "validation_metrics.csv",
    index=False
)

summary = metrics.groupby("model").agg(
    runs=("f1", "count"),
    f1_mean=("f1", "mean"),
    f1_std=("f1", "std"),
    precision_mean=("precision", "mean"),
    recall_mean=("recall", "mean"),
    average_precision=("pr_auc_ap", "mean"),
    roc_auc=("roc_auc", "mean"),
    brier_score=("brier_score", "mean")
).reset_index()

summary.to_csv(
    RESULTS / "validation_summary.csv",
    index=False
)

with (RESULTS / "validation_metrics.json").open("w") as file:

    json.dump(metric_records, file, indent=4)

assert len(metric_records) == 7

assert len(summary) == 5

print("\n" + "=" * 65)
print("BASELINE VALIDATION SUMMARY")
print("=" * 65)

print(
    summary.round(4).to_string(index=False)
)

print("\n[PASS] All five baseline architectures trained")
print("[PASS] Seven model runs completed")
print("[PASS] Validation thresholds saved")
print("[PASS] Trained models saved")
print("[PASS] Test datasets remain untouched")

print("\nBASELINE TRAINING COMPLETED SUCCESSFULLY")
