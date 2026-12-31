import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    precision_recall_curve
)

ROOT = Path.cwd()

HISTORY = 60

MANIFEST = (
    ROOT /
    "Datasets/processed/research_dataset/dataset_manifest.csv"
)

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_sequences(split):

    assert split in ["train", "validation"]

    manifest = pd.read_csv(MANIFEST)

    train_parents = set(
        manifest.loc[
            manifest["split"] == "train",
            "parent_episode_id"
        ]
    )

    validation_parents = set(
        manifest.loc[
            manifest["split"] == "validation",
            "parent_episode_id"
        ]
    )

    assert not train_parents.intersection(
        validation_parents
    )

    selected = manifest[
        manifest["split"] == split
    ]

    expected_episodes = {
        "train": 72,
        "validation": 48
    }

    assert len(selected) == expected_episodes[split]

    sequences = []
    sensors = []
    labels = []
    metadata = []

    for entry in selected.to_dict("records"):

        with np.load(
            ROOT / entry["observation_path"],
            allow_pickle=False
        ) as file:

            x = file["x"].astype(np.float32)

        with np.load(
            ROOT / entry["label_path"],
            allow_pickle=False
        ) as file:

            target = file["recurrence_target"]

        assert x.ndim == 3
        assert x.shape[1:] == (3, 5)
        assert target.shape == x.shape[:2]
        assert np.isfinite(x).all()

        t, s = np.where(target >= 0)

        if len(t) == 0:
            continue

        assert (t >= HISTORY - 1).all()
        assert (t + 20 < len(x)).all()

        frames = (
            t[:, None] +
            np.arange(-HISTORY + 1, 1)[None, :]
        )

        flat = x.reshape(len(x), 15)

        window = flat[frames]

        assert window.shape == (
            len(t), HISTORY, 15
        )

        assert np.array_equal(
            window[:, -1],
            flat[t]
        )

        assert np.array_equal(
            window[:, 0],
            flat[t - HISTORY + 1]
        )

        y = target[t, s].astype(np.float32)

        assert np.isin(y, [0, 1]).all()

        sequences.append(window)
        sensors.append(s.astype(np.int64))
        labels.append(y)

        metadata.append(
            pd.DataFrame({
                "episode_id": entry["episode_id"],
                "parent_episode_id":
                    entry["parent_episode_id"],
                "scenario": entry["scenario"],
                "frame_index": t,
                "sensor_index": s,
                "target": y.astype(int)
            })
        )

    X = np.ascontiguousarray(
        np.concatenate(sequences)
    )

    S = np.concatenate(sensors)
    Y = np.concatenate(labels)

    meta = pd.concat(
        metadata,
        ignore_index=True
    )

    expected_targets = {
        "train": 63537,
        "validation": 42593
    }

    assert len(Y) == expected_targets[split]

    assert len(X) == len(S) == len(Y) == len(meta)

    assert not meta.duplicated(
        [
            "episode_id",
            "frame_index",
            "sensor_index"
        ]
    ).any()

    assert len(np.unique(Y)) == 2

    print(
        "[PASS]", split,
        "| Samples:", len(Y),
        "| Positive:", int(Y.sum()),
        "| Input shape:", X.shape,
        flush=True
    )

    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(S),
        torch.from_numpy(Y)
    )

    return dataset, meta

def make_loader(dataset, batch_size, shuffle, seed):

    generator = torch.Generator()

    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

@torch.no_grad()
def predict_probabilities(model, loader, device):

    model.eval()

    probabilities = []
    targets = []

    for x, sensor, y in loader:

        x = x.to(device, non_blocking=True)

        sensor = sensor.to(
            device,
            non_blocking=True
        )

        logits = model(x, sensor)

        probabilities.append(
            torch.sigmoid(logits).cpu().numpy()
        )

        targets.append(y.numpy())

    return (
        np.concatenate(probabilities),
        np.concatenate(targets)
    )

def select_threshold(y, probability):

    precision, recall, thresholds = (
        precision_recall_curve(y, probability)
    )

    f1 = (
        2 * precision[:-1] * recall[:-1] /
        (
            precision[:-1] +
            recall[:-1] +
            1e-12
        )
    )

    return float(
        thresholds[np.argmax(f1)]
    )

def calculate_metrics(y, probability, threshold):

    predictions = (
        probability >= threshold
    ).astype(int)

    return {

        "accuracy":
            float(accuracy_score(y, predictions)),

        "precision":
            float(
                precision_score(
                    y, predictions, zero_division=0
                )
            ),

        "recall":
            float(
                recall_score(
                    y, predictions, zero_division=0
                )
            ),

        "f1":
            float(
                f1_score(
                    y, predictions, zero_division=0
                )
            ),

        "average_precision":
            float(
                average_precision_score(y, probability)
            ),

        "roc_auc":
            float(
                roc_auc_score(y, probability)
            ),

        "brier_score":
            float(
                brier_score_loss(y, probability)
            )
    }
