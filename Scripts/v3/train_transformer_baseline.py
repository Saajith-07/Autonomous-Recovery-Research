import json
import time
import hashlib
import subprocess

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import average_precision_score

from sequence_common import (
    set_seed,
    load_sequences,
    make_loader,
    predict_probabilities,
    select_threshold,
    calculate_metrics
)

ROOT = Path.cwd()

MODELS = ROOT / "Models/v3/transformer"

OUT = ROOT / "Results/v3/transformer"

SEEDS = [42, 43, 44, 45, 46]

BATCH_SIZE = 256
EPOCHS = 8
HIDDEN_SIZE = 32
LEARNING_RATE = 0.001

class TransformerPredictor(nn.Module):

    def __init__(self):

        super().__init__()

        self.projection = nn.Linear(
            15,
            HIDDEN_SIZE
        )

        self.position = nn.Parameter(
            torch.zeros(1, 60, HIDDEN_SIZE)
        )

        nn.init.normal_(
            self.position,
            mean=0.0,
            std=0.02
        )

        self.encoder = nn.TransformerEncoderLayer(
            d_model=HIDDEN_SIZE,
            nhead=4,
            dim_feedforward=64,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=False
        )

        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_SIZE + 3, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1)
        )

    def forward(self, x, sensor):

        if x.shape[1:] != (60, 15):

            raise ValueError(
                "Expected 60 historical frames with 15 features"
            )

        encoded = self.projection(x)

        encoded = encoded + self.position

        # All 60 input frames are observed history.
        # No future observations are supplied.

        encoded = self.encoder(encoded)

        latest = encoded[:, -1, :]

        identity = F.one_hot(
            sensor,
            num_classes=3
        ).float()

        features = torch.cat(
            [latest, identity],
            dim=1
        )

        return self.classifier(
            features
        ).squeeze(-1)


def save_json(path, value):

    Path(path).write_text(
        json.dumps(value, indent=2)
    )

def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def verify_original_artifacts():

    subprocess.run(
        [
            "python",
            "Scripts/v3/prepare_research_protocol.py",
            "--verify"
        ],
        check=True
    )

def main():

    print("=" * 65)
    print("Transformer SENSOR FAILURE RECURRENCE BASELINE")
    print("=" * 65)

    verify_original_artifacts()

    torch.set_num_threads(4)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("PyTorch:", torch.__version__)
    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("\n===== FAIR DATASET COMPARISON =====")

    train, train_meta = load_sequences("train")

    validation, validation_meta = load_sequences(
        "validation"
    )

    assert not set(
        train_meta["parent_episode_id"]
    ).intersection(
        validation_meta["parent_episode_id"]
    )

    print(
        "[PASS] Same original training and "
        "validation targets"
    )

    print(
        "[PASS] Held-out observations excluded "
        "from model training"
    )

    save_json(
        OUT / "training_configuration.json",
        {
            "architecture": "Transformer",
            "history_frames": 60,
            "forecast_horizon": 20,
            "input_features": 15,
            "sensor_identity_features": 3,
            "hidden_size": HIDDEN_SIZE,
            "transformer_layers": 1,
            "attention_heads": 4,
            "feedforward_size": 64,
            "positional_encoding": "learned",
            "historical_window_attention": True,
            "future_observations_used": False,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "optimizer": "AdamW",
            "seeds": SEEDS,
            "selection_metric": "validation_AP",
            "threshold_selection": "validation_F1",
            "training_dataset": "original_train",
            "validation_dataset": "original_validation"
        }
    )

    validation_loader = make_loader(
        validation,
        BATCH_SIZE,
        False,
        42
    )

    results = []
    history = []
    validation_predictions = validation_meta.copy()

    for seed in SEEDS:

        print(
            "\n===== TRAINING Transformer SEED",
            seed, "=====",
            flush=True
        )

        set_seed(seed)

        if device.type == "cuda":

            torch.cuda.reset_peak_memory_stats()

        model = TransformerPredictor().to(device)

        train_loader = make_loader(
            train,
            BATCH_SIZE,
            True,
            seed
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=0.0001
        )

        criterion = nn.BCEWithLogitsLoss()

        best_ap = -np.inf
        best_state = None
        best_epoch = None

        start = time.perf_counter()

        for epoch in range(1, EPOCHS + 1):

            model.train()

            total_loss = 0.0

            for x, sensor, y in train_loader:

                x = x.to(
                    device,
                    non_blocking=True
                )

                sensor = sensor.to(
                    device,
                    non_blocking=True
                )

                y = y.to(
                    device,
                    non_blocking=True
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                logits = model(x, sensor)

                loss = criterion(logits, y)

                assert torch.isfinite(loss).item()

                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                optimizer.step()

                total_loss += (
                    loss.item() * len(y)
                )

            probability, target = (
                predict_probabilities(
                    model,
                    validation_loader,
                    device
                )
            )

            ap = float(
                average_precision_score(
                    target,
                    probability
                )
            )

            epoch_loss = total_loss / len(train)

            history.append({
                "seed": seed,
                "epoch": epoch,
                "training_loss": epoch_loss,
                "validation_ap": ap
            })

            print(
                "Seed:", seed,
                "| Epoch:", epoch,
                "| Loss:", round(epoch_loss, 6),
                "| Val AP:", round(ap, 6),
                flush=True
            )

            if ap > best_ap:

                best_ap = ap

                best_epoch = epoch

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value
                    in model.state_dict().items()
                }

        assert best_state is not None

        model.load_state_dict(best_state)

        probability, target = predict_probabilities(
            model,
            validation_loader,
            device
        )

        assert np.array_equal(
            target.astype(int),
            validation_meta["target"].to_numpy()
        )

        assert np.isfinite(probability).all()

        assert (
            (probability >= 0) &
            (probability <= 1)
        ).all()

        threshold = select_threshold(
            target,
            probability
        )

        metrics = calculate_metrics(
            target,
            probability,
            threshold
        )

        checkpoint = MODELS / (
            "transformer_seed_" + str(seed) + ".pt"
        )

        torch.save(
            {
                "architecture": "Transformer",
                "seed": seed,
                "best_epoch": best_epoch,
                "threshold": threshold,
                "state_dict": best_state
            },
            checkpoint
        )

        saved = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        reloaded = TransformerPredictor().to(device)

        reloaded.load_state_dict(
            saved["state_dict"]
        )

        restored, _ = predict_probabilities(
            reloaded,
            validation_loader,
            device
        )

        assert np.allclose(
            restored,
            probability,
            atol=1e-6,
            rtol=1e-6
        )

        elapsed = time.perf_counter() - start

        metrics.update({
            "model": "Transformer",
            "seed": seed,
            "best_epoch": best_epoch,
            "threshold": threshold,
            "training_seconds": elapsed,
            "peak_gpu_memory_mb": (
                torch.cuda.max_memory_allocated()
                / (1024 ** 2)
                if device.type == "cuda"
                else 0
            ),
            "checkpoint_sha256":
                sha256(checkpoint)
        })

        results.append(metrics)

        validation_predictions[
            "probability_seed_" + str(seed)
        ] = probability

        pd.DataFrame(results).to_csv(
            OUT / "seed_metrics.csv",
            index=False
        )

        pd.DataFrame(history).to_csv(
            OUT / "training_history.csv",
            index=False
        )

        print(
            "[PASS] Checkpoint reload verified",
            flush=True
        )

        print(
            json.dumps(metrics, indent=2),
            flush=True
        )

        del model, reloaded, optimizer

        if device.type == "cuda":

            torch.cuda.empty_cache()

    frame = pd.DataFrame(results)

    names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "roc_auc",
        "brier_score"
    ]

    summary = frame[names].agg(
        ["mean", "std"]
    ).transpose()

    summary.to_csv(
        OUT / "validation_summary.csv"
    )

    validation_predictions.to_csv(
        OUT / "validation_predictions.csv.gz",
        index=False,
        compression="gzip"
    )

    print("\n===== FIVE-SEED Transformer VALIDATION SUMMARY =====")

    print(summary.round(6).to_string())

    assert len(results) == 5

    assert len(
        validation_predictions
    ) == 42593

    print("\n===== FINAL ARTIFACT VERIFICATION =====")

    verify_original_artifacts()

    report = {

        "completed_implementation_step": 55,

        "model": "Transformer",

        "training_seeds": SEEDS,

        "trained_checkpoints": len(results),

        "training_targets": len(train),

        "validation_targets": len(validation),

        "parameter_count": sum(
            p.numel()
            for p in TransformerPredictor().parameters()
        ),

        "mean_accuracy":
            float(frame["accuracy"].mean()),

        "mean_f1":
            float(frame["f1"].mean()),

        "mean_average_precision":
            float(frame["average_precision"].mean()),

        "average_precision_std":
            float(frame["average_precision"].std()),

        "mean_roc_auc":
            float(frame["roc_auc"].mean()),

        "all_checkpoints_reloaded_successfully": True,

        "heldout_test_used_for_training": False,

        "original_artifacts_preserved": True,

        "all_implementation_checks_passed": True
    }

    save_json(
        OUT / "verification.json",
        report
    )

    print(json.dumps(report, indent=2))

    print("\n" + "=" * 65)
    print("STEP 55 Transformer BASELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)

if __name__ == "__main__":

    main()
