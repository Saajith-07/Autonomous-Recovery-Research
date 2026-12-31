import sys
import json
import time
import hashlib

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))

from recurrence_memory import build_features

from streaming_recurrence import StreamingRecurrence

from risk_calibration import apply_calibration

DATA = ROOT / "Datasets/processed/research_dataset"

OUT = ROOT / "Results/v3/inference"

MODEL_PATH = (
    ROOT /
    "Models/proposed/history_aware_recurrence.joblib"
)

CAL_PATH = (
    ROOT /
    "Models/v3/calibration/proposed_v1.json"
)


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


original_hash = digest(MODEL_PATH)

calibration_hash = digest(CAL_PATH)

model = joblib.load(MODEL_PATH)["model"]

calibration = json.loads(
    CAL_PATH.read_text()
)

print("=" * 65)
print("STREAMING RECURRENCE INFERENCE OPTIMIZATION")
print("=" * 65)

manifest = pd.read_csv(
    DATA / "dataset_manifest.csv"
)

validation = manifest[
    manifest["split"] == "validation"
].copy()

assert len(validation) == 48


def load_observation(row):

    path = Path(row["observation_path"])

    if not path.is_file():
        path = DATA / path

    with np.load(
        path,
        allow_pickle=False
    ) as file:

        return file["x"]


def verify_episode(x, name):

    n = len(x)

    frames = np.repeat(
        np.arange(59, n),
        3
    )

    sensors = np.tile(
        np.arange(3),
        n - 59
    )

    reference = build_features(
        x, frames, sensors,
        include_memory=True
    )

    worker = StreamingRecurrence()

    produced = []

    for t in range(n):

        feature = worker.update(x[t])

        if t < 59:

            assert feature is None

        else:

            produced.append(feature)

    optimized = np.concatenate(
        produced, axis=0
    )

    np.testing.assert_allclose(
        reference,
        optimized,
        rtol=1e-6,
        atol=1e-6
    )

    p1 = model.predict_proba(
        reference
    )[:, 1]

    p2 = model.predict_proba(
        optimized
    )[:, 1]

    np.testing.assert_allclose(
        p1, p2,
        rtol=1e-8,
        atol=1e-8
    )

    maximum_feature_difference = float(
        np.max(
            np.abs(reference - optimized)
        )
    )

    maximum_probability_difference = float(
        np.max(
            np.abs(p1 - p2)
        )
    )

    print(
        "[PASS]", name,
        "| Predictions:", len(p1),
        "| Maximum feature difference:",
        maximum_feature_difference,
        "| Maximum probability difference:",
        maximum_probability_difference,
        flush=True
    )

    return {
        "episode": name,
        "frames": n,
        "predictions": len(p1),
        "maximum_feature_difference":
            maximum_feature_difference,
        "maximum_probability_difference":
            maximum_probability_difference
    }


print("\n===== SYNTHETIC MEMORY BOUNDARY TEST =====")

rng = np.random.default_rng(42)

synthetic = np.ones(
    (1300, 3, 5),
    dtype=np.float32
)

synthetic[:, :, 4] = rng.uniform(
    0, 1, size=(1300, 3)
)

# Exercise onset, recovery, overlapping failure,
# quality degradation, and long-window expiration.

synthetic[0:5, 0, 0] = 0
synthetic[65:95, 0, 0] = 0
synthetic[295:315, 1, 3] = 0
synthetic[599:610, 2, 0] = 0
synthetic[650:700, 0, 2] = -4
synthetic[681:720, 1, 0] = 0
synthetic[900:925, 2, 0] = 0

records = [
    verify_episode(
        synthetic,
        "synthetic_boundary_test"
    )
]

print("\n===== VALIDATION FEATURE EQUIVALENCE =====")

selected = validation.groupby(
    "scenario",
    sort=True
).head(1)

for row in selected.to_dict("records"):

    x = load_observation(row)

    records.append(
        verify_episode(
            x,
            str(row["episode_id"])
        )
    )

pd.DataFrame(records).to_csv(
    OUT / "equivalence_results.csv",
    index=False
)

print("\n===== FULL VALIDATION TARGET EQUIVALENCE =====")

reference = pd.read_csv(
    ROOT /
    "Results/v3/calibration/calibration_predictions.csv.gz"
)

meta = reference.copy()

expected = reference[
    "proposed_v1_original"
].to_numpy(dtype=float)

streamed = np.full(
    len(reference),
    np.nan
)

manifest_index = validation.set_index(
    "episode_id"
)

for index, (episode, positions) in enumerate(
    meta.groupby("episode_id").indices.items(),
    1
):

    row = manifest_index.loc[episode]

    x = load_observation(row)

    # Build features only from observations available
    # at the current frame.

    worker = StreamingRecurrence()

    features = []

    for t in range(len(x)):

        current = worker.update(x[t])

        if current is not None:

            features.append(current)

    features = np.stack(features)

    frames = meta.iloc[
        positions
    ]["frame_index"].to_numpy(dtype=int)

    sensors = meta.iloc[
        positions
    ]["sensor_index"].to_numpy(dtype=int)

    extracted = features[
        frames - 59,
        sensors
    ]

    streamed[positions] = model.predict_proba(
        extracted
    )[:, 1]

    if index % 10 == 0:

        print(
            "Verified validation episodes:",
            index,
            flush=True
        )

assert len(streamed) == 42593

assert np.isfinite(streamed).all()

np.testing.assert_allclose(
    expected,
    streamed,
    rtol=1e-8,
    atol=1e-8
)

assert np.isclose(
    average_precision_score(
        meta["target"], expected
    ),
    average_precision_score(
        meta["target"], streamed
    ),
    atol=1e-12
)

print("[PASS] All 42,593 validation scores preserved")

print("\n===== PAIRED CPU INFERENCE BENCHMARK =====")

benchmark = []

for row in selected.head(3).to_dict("records"):

    x = load_observation(row)

    for history_length in [60, 300, 600, 1000]:

        if len(x) < history_length + 10:

            continue

        worker = StreamingRecurrence()

        for observation in x[:history_length - 1]:

            worker.update(observation)

        for t in range(
            history_length - 1,
            history_length + 9
        ):

            def original_inference():

                features = build_features(
                    x[:t + 1],
                    np.array([t, t, t]),
                    np.array([0, 1, 2]),
                    include_memory=True
                )

                p = model.predict_proba(
                    features
                )[:, 1]

                return apply_calibration(
                    p, calibration
                )

            def optimized_inference():

                features = worker.update(x[t])

                p = model.predict_proba(
                    features
                )[:, 1]

                return apply_calibration(
                    p, calibration
                )

            # Alternate execution order to reduce
            # systematic timing-order bias.

            if t % 2 == 0:

                start = time.perf_counter_ns()

                p1 = original_inference()

                original_ms = (
                    time.perf_counter_ns() - start
                ) / 1e6

                start = time.perf_counter_ns()

                p2 = optimized_inference()

                optimized_ms = (
                    time.perf_counter_ns() - start
                ) / 1e6

            else:

                start = time.perf_counter_ns()

                p2 = optimized_inference()

                optimized_ms = (
                    time.perf_counter_ns() - start
                ) / 1e6

                start = time.perf_counter_ns()

                p1 = original_inference()

                original_ms = (
                    time.perf_counter_ns() - start
                ) / 1e6

            np.testing.assert_allclose(
                p1,
                p2,
                atol=1e-8,
                rtol=1e-8
            )

            benchmark.append({
                "episode": row["episode_id"],
                "history_length": history_length,
                "frame": t,
                "original_ms": original_ms,
                "optimized_ms": optimized_ms
            })

timing = pd.DataFrame(benchmark)

assert len(timing) > 0

timing.to_csv(
    OUT / "paired_latency_samples.csv",
    index=False
)

summary = []

for length, group in timing.groupby(
    "history_length"
):

    before = group["original_ms"].mean()

    after = group["optimized_ms"].mean()

    summary.append({
        "history_frames": int(length),
        "paired_samples": len(group),
        "original_mean_ms": before,
        "optimized_mean_ms": after,
        "original_p95_ms": group[
            "original_ms"
        ].quantile(0.95),
        "optimized_p95_ms": group[
            "optimized_ms"
        ].quantile(0.95),
        "speedup": before / after,
        "latency_reduction_percent":
            100 * (1 - after / before)
    })

summary = pd.DataFrame(summary)

print(summary.round(4).to_string(index=False))

summary.to_csv(
    OUT / "latency_comparison.csv",
    index=False
)

print("\n===== FINAL INTEGRITY VERIFICATION =====")

assert digest(MODEL_PATH) == original_hash

assert digest(CAL_PATH) == calibration_hash

print("[PASS] Original classifier unchanged")
print("[PASS] Calibration checkpoint unchanged")

old_mean = float(timing["original_ms"].mean())

new_mean = float(timing["optimized_ms"].mean())

verification = {
    "completed_implementation_step": 58,
    "validated_prediction_targets": len(streamed),
    "maximum_validation_probability_difference":
        float(np.max(np.abs(expected - streamed))),
    "average_precision_preserved": True,
    "boundary_tests_passed": True,
    "paired_benchmark_samples": len(timing),
    "original_mean_latency_ms": old_mean,
    "optimized_mean_latency_ms": new_mean,
    "speedup": old_mean / new_mean,
    "latency_reduction_percent":
        100 * (1 - new_mean / old_mean),
    "prediction_equivalence_verified": True,
    "benchmark_type":
        "local_cpu_feature_prediction_calibration",
    "live_carla_latency_verified": False,
    "original_model_unchanged": True,
    "calibration_unchanged": True,
    "heldout_test_loaded": False,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(verification, indent=4)
)

print(json.dumps(verification, indent=4))

print("=" * 65)
print("STEP 58 INFERENCE OPTIMIZATION COMPLETED")
print("=" * 65)
