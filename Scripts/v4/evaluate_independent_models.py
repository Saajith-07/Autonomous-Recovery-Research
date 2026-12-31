import ast
import sys
import math
import time
import json
import hashlib

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    brier_score_loss,
    log_loss
)

ROOT = Path.cwd()

for directory in [
    "Scripts",
    "Scripts/v3",
    "Scripts/v4"
]:
    sys.path.insert(0, str(ROOT / directory))

from recurrence_memory import (
    observable_faults,
    build_features
)

from recurrence_hazard_features import (
    encode_features,
    feature_names
)

from risk_calibration import apply_calibration

from survival_predictor import predict_risk

from sequence_common import (
    load_sequences,
    predict_probabilities
)

from recovery_supervisor import RecoverySupervisor

from fallback_aware_supervisor import (
    FallbackAwareSupervisor
)

OUT = ROOT / "Results/v4/independent_evaluation"

DATA = ROOT / "Datasets/processed/v4/final_independent"

RAW = ROOT / "Datasets/raw/v4/final_independent"

PROTOCOL = ROOT / "Results/v4/independent_protocol"

SCHEDULES = (
    ROOT /
    "Datasets/processed/v4/independent_schedules"
)

SENSORS = ["camera", "lidar", "radar"]

torch.set_num_threads(4)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

started = time.perf_counter()


def sha(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def extract_function(path, name, namespace):

    tree = ast.parse(path.read_text())

    definitions = [
        node for node in tree.body

        if isinstance(node, ast.FunctionDef)
        and node.name == name
    ]

    assert len(definitions) == 1, (path, name)

    module = ast.Module(
        body=definitions,
        type_ignores=[]
    )

    ast.fix_missing_locations(module)

    exec(
        compile(module, str(path), "exec"),
        namespace
    )

    return namespace[name]


def verify_hashes(inventory):

    for path, expected in inventory.items():

        assert sha(ROOT / path) == expected, (
            "Artifact changed: " + path
        )


print("=" * 65)
print("V4 FINAL INDEPENDENT EVALUATION")
print("=" * 65)

print("PyTorch device:", device)

if device.type == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

assert not (
    OUT / "verification.json"
).exists(), "Final evaluation already completed"

print("===== PROTECTED RESEARCH VERIFICATION =====")

protected = load_json(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

verify_hashes(protected)

print(
    "[PASS]",
    len(protected),
    "previous research artifacts unchanged"
)

frozen = load_json(
    PROTOCOL / "frozen_artifacts.json"
)

verify_hashes(frozen)

print(
    "[PASS]",
    len(frozen),
    "frozen model and configuration artifacts unchanged"
)

collection = pd.read_csv(
    ROOT /
    "Results/v4/independent_collection/verified_collection.csv"
)

assert len(collection) == 30

assert collection["episode_id"].is_unique

assert set(collection["seed"]) == set(
    range(401, 431)
)

collection = collection.set_index("episode_id")

schedule_freeze = load_json(
    SCHEDULES / "schedule_freeze.json"
)

assert len(schedule_freeze["schedules"]) == 120

assert sha(
    ROOT / "Scripts/v4/final_fault_schedules.py"
) == schedule_freeze["generator_sha256"]

assert sha(
    ROOT / "Scripts/v4/collect_independent_episode.py"
) == schedule_freeze["collector_sha256"]

assert sha(
    PROTOCOL / "fault_schedule_manifest.csv"
) == schedule_freeze["manifest_sha256"]

input_hashes = {}

for parent, entry in collection.iterrows():

    folder = RAW / parent

    for filename, field in [
        ("sensor_telemetry.csv", "csv_sha256"),
        ("results.json", "report_sha256")
    ]:

        path = folder / filename

        assert sha(path) == entry[field]

        input_hashes[
            str(path.relative_to(ROOT))
        ] = entry[field]

for entry in schedule_freeze["schedules"]:

    path = ROOT / entry["path"]

    assert sha(path) == entry["sha256"]

    input_hashes[entry["path"]] = entry["sha256"]

print("[PASS] Raw telemetry and fault schedules verified")

scaler = load_json(
    ROOT /
    "Datasets/processed/research_dataset/training_scaler.json"
)

assert scaler["fit_split"] == "train"

# Reuse the original tested normalization function
# without executing the original evaluation script.

namespace = {
    "np": np,
    "pd": pd,
    "SENSORS": SENSORS,
    "scaler": scaler,
    "observable_faults": observable_faults,
    "RecoverySupervisor": RecoverySupervisor,
    "FallbackAwareSupervisor": FallbackAwareSupervisor
}

make_observations = extract_function(
    ROOT / "Scripts/final_independent_evaluation.py",
    "make_observations",
    namespace
)

apply_faults = extract_function(
    ROOT / "Scripts/v4/generate_diverse_faults.py",
    "apply_faults",
    namespace
)

make_labels = extract_function(
    ROOT / "Scripts/v4/generate_diverse_faults.py",
    "labels",
    namespace
)

replay = extract_function(
    ROOT / "Scripts/v4/calibrate_recovery.py",
    "replay",
    namespace
)

load_classes = extract_function(
    ROOT / "Scripts/v3/statistical_analysis.py",
    "load_classes",
    {
        "ast": ast,
        "torch": torch,
        "nn": nn,
        "F": F,
        "np": np,
        "math": math
    }
)

print("[PASS] Verified normalization and label functions reused")
print("[PASS] No training scripts executed")

print("===== LOADING FROZEN PREDICTORS =====")

short = joblib.load(
    ROOT /
    "Models/baseline_prediction/gradient_boosting.joblib"
)["model"]

v1 = joblib.load(
    ROOT /
    "Models/proposed/history_aware_recurrence.joblib"
)["model"]

v2 = joblib.load(
    ROOT / "Models/v2/robust_predictor.joblib"
)

v4 = joblib.load(
    ROOT / "Models/v4/selected_predictor.joblib"
)

assert v4["selected_candidate"] == "v4_target_cross"

assert v4["development_gate_passed"]

assert v4["feature_names"] == feature_names(
    v4["variant"]
)

survival = joblib.load(
    ROOT /
    "Models/v3/survival/discrete_time_hazard.joblib"
)

calibration_v3 = load_json(
    ROOT / "Models/v3/calibration/proposed_v1.json"
)

calibration_v4 = load_json(
    ROOT / "Models/v4/calibration.json"
)

policy_v3 = load_json(
    ROOT / "Configs/v3/frozen_recovery_policy.json"
)["selected_policy"]["parameters"]

policy_v4 = load_json(
    ROOT / "Configs/v4/frozen_recovery_policy.json"
)

assert policy_v4["predictor_sha256"] == sha(
    ROOT / "Models/v4/selected_predictor.joblib"
)

assert policy_v4["calibrator_sha256"] == sha(
    ROOT / "Models/v4/calibration.json"
)

policies = {

    "short_history": {
        "risk": "short_history",
        "type": "fixed",
        "parameters": {
            "dwell_frames": 5,
            "risk_threshold": 0.3
        }
    },

    "proposed_v1": {
        "risk": "proposed_v1",
        "type": "fixed",
        "parameters": {
            "dwell_frames": 5,
            "risk_threshold": 0.2
        }
    },

    "proposed_v3": {
        "risk": "proposed_v3",
        "type": "fallback_aware",
        "parameters": policy_v3
    },

    "proposed_v4": policy_v4["configuration"]
}

print("[PASS] Frozen predictors and recovery policies loaded")

print("===== NEURAL CHECKPOINT RECONSTRUCTION =====")

validation_dataset, validation_meta = load_sequences(
    "validation"
)

validation_sample = TensorDataset(*[
    tensor[:256]
    for tensor in validation_dataset.tensors
])

validation_loader = DataLoader(
    validation_sample,
    batch_size=256,
    shuffle=False
)

source_paths = {
    "gru":
        ROOT / "Scripts/v3/train_gru_baseline.py",

    "tcn":
        ROOT / "Scripts/v3/train_tcn_optimized.py",

    "transformer":
        ROOT / "Scripts/v3/train_transformer_baseline.py"
}

neural_models = {}

neural_audit = []

for name, source in source_paths.items():

    classes = load_classes(source)

    previous = pd.read_csv(
        ROOT / "Results/v3" /
        name / "validation_predictions.csv.gz"
    )

    neural_models[name] = []

    for seed in [42, 43, 44, 45, 46]:

        path = (
            ROOT / "Models/v3" / name /
            f"{name}_seed_{seed}.pt"
        )

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        model = None

        for cls in classes:

            try:

                candidate = cls()

                candidate.load_state_dict(
                    checkpoint["state_dict"],
                    strict=True
                )

            except (RuntimeError, TypeError):

                continue

            model = candidate.to(device)
            break

        assert model is not None, (name, seed)

        model.eval()

        p, _ = predict_probabilities(
            model,
            validation_loader,
            device
        )

        expected = previous[
            f"probability_seed_{seed}"
        ].to_numpy()[:256]

        np.testing.assert_allclose(
            np.asarray(p).reshape(-1),
            expected,
            atol=2e-5,
            rtol=2e-5
        )

        neural_models[name].append(model)

        neural_audit.append({
            "model": name,
            "seed": seed,
            "sha256": sha(path),
            "validation_reload_verified": True
        })

        print(
            "[PASS]", name,
            "| Seed:", seed,
            flush=True
        )

assert len(neural_audit) == 15

pd.DataFrame(neural_audit).to_csv(
    OUT / "neural_checkpoint_audit.csv",
    index=False
)

del validation_dataset
del validation_meta
del validation_loader
del validation_sample

evaluation_lock = {
    "script_sha256": sha(Path(__file__)),
    "protected_artifacts": len(protected),
    "model_artifacts": frozen,
    "input_hashes": input_hashes,
    "primary_predictor": "proposed_v4_raw",
    "primary_baseline": "short_history",
    "primary_metric": "average_precision",
    "primary_population": "ground_truth_recovery_eligible",
    "secondary_population": "observable_aligned_eligible",
    "common_f1_threshold": 0.5,
    "v4_validation_threshold": float(v4["threshold"]),
    "bootstrap_unit": "parent_episode_id",
    "bootstrap_replicates": 5000,
    "retraining": False,
    "test_based_selection": False
}

lock_path = OUT / "evaluation_freeze.json"

if lock_path.exists():

    assert load_json(lock_path) == evaluation_lock

else:

    lock_path.write_text(
        json.dumps(evaluation_lock, indent=4)
    )

print("[PASS] Evaluation implementation frozen")

print("===== INDEPENDENT DATA AND MODEL EVALUATION =====")

prediction_parts = []
manifest_rows = []
recovery_rows = []
latency_rows = []

parent_cache = {}

for number, entry in enumerate(
    schedule_freeze["schedules"], 1
):

    parent = entry["parent_episode_id"]
    family = entry["fault_family"]

    episode_id = parent + "__" + family

    if parent not in parent_cache:

        source = pd.read_csv(
            RAW / parent / "sensor_telemetry.csv"
        ).sort_values("step").reset_index(drop=True)

        assert len(source) == 1200

        assert source["step"].tolist() == list(
            range(1200)
        )

        assert source["injected_fault"].eq(0).all()

        original, natural_missing = make_observations(
            source,
            np.zeros((1200, 3), dtype=np.float32),
            np.zeros((1200, 3), dtype=np.int8)
        )

        assert original.shape == (1200, 3, 5)

        parent_cache[parent] = (
            original,
            natural_missing
        )

    original, natural_missing = parent_cache[parent]

    with np.load(
        ROOT / entry["path"],
        allow_pickle=False
    ) as schedule:

        severity = schedule["severity"]
        mode = schedule["fault_mode"]

        expected_active = schedule["failure_active"]
        expected_onset = schedule["failure_onset"]

    x = apply_faults(
        original,
        severity,
        mode
    )

    (
        active,
        onset,
        target,
        observable_eligible,
        aligned,
        late
    ) = make_labels(severity, x)

    np.testing.assert_array_equal(
        active,
        expected_active
    )

    np.testing.assert_array_equal(
        onset,
        expected_onset
    )

    assert np.array_equal(
        original[:, :, 4],
        x[:, :, 4]
    )

    assert np.isfinite(x).all()

    folder = DATA / episode_id

    folder.mkdir(parents=True, exist_ok=True)

    observation_path = folder / "observations.npz"
    label_path = folder / "labels.npz"

    np.savez_compressed(
        observation_path,
        x=x,
        natural_missing=natural_missing
    )

    np.savez_compressed(
        label_path,
        severity=severity,
        fault_mode=mode,
        failure_active=active,
        failure_onset=onset,
        recurrence_target=target,
        recovery_eligible=target >= 0,
        observable_eligible=observable_eligible,
        aligned_eligible=aligned
    )

    manifest_rows.append({
        "episode_id": episode_id,
        "parent_episode_id": parent,
        "scenario": family,
        "split": "final_independent",
        "fault_seed": str(entry["seed"]),
        "observation_path":
            str(observation_path.relative_to(ROOT)),
        "label_path":
            str(label_path.relative_to(ROOT)),
        "eligible_targets": int((target >= 0).sum()),
        "positive_targets": int((target == 1).sum()),
        "observable_aligned_targets": int(aligned.sum()),
        "late_age_targets": int(late.sum()),
        "observation_sha256": sha(observation_path),
        "label_sha256": sha(label_path)
    })

    n = len(x)

    t_all = np.repeat(np.arange(59, n), 3)
    s_all = np.tile(np.arange(3), n - 59)

    feature_started = time.perf_counter()

    full = build_features(
        x,
        t_all,
        s_all,
        include_memory=True
    )

    full_feature_ms = (
        time.perf_counter() - feature_started
    ) * 1000

    feature_started = time.perf_counter()

    new = encode_features(
        x,
        t_all,
        s_all,
        v4["variant"]
    )

    new_feature_ms = (
        time.perf_counter() - feature_started
    ) * 1000

    def timed_probability(name, model, features):

        start = time.perf_counter()

        p = model.predict_proba(features)[:, 1]

        latency_rows.append({
            "episode_id": episode_id,
            "model": name,
            "device": "cpu",
            "scope": "classifier_batch_only",
            "samples": len(p),
            "elapsed_ms":
                (time.perf_counter() - start) * 1000
        })

        return p

    p_short = timed_probability(
        "short_history",
        short,
        full[:, :102]
    )

    p_v1 = timed_probability(
        "proposed_v1",
        v1,
        full
    )

    p_v2 = timed_probability(
        "proposed_v2",
        v2["model"],
        full if v2["include_memory"] else full[:, :102]
    )

    p_v4_raw = timed_probability(
        "proposed_v4_raw",
        v4["model"],
        new
    )

    p_v3 = apply_calibration(
        p_v1,
        calibration_v3
    )

    p_v4 = apply_calibration(
        p_v4_raw,
        calibration_v4
    )

    latency_rows.extend([
        {
            "episode_id": episode_id,
            "model": "legacy_full_features",
            "device": "cpu",
            "scope": "shared_feature_extraction",
            "samples": len(t_all),
            "elapsed_ms": full_feature_ms
        },
        {
            "episode_id": episode_id,
            "model": "v4_target_cross_features",
            "device": "cpu",
            "scope": "feature_extraction",
            "samples": len(t_all),
            "elapsed_ms": new_feature_ms
        }
    ])

    eligible = target[t_all, s_all] >= 0

    t = t_all[eligible]
    s = s_all[eligible]

    y = target[t, s].astype(int)

    assert len(y) > 0

    windows = x.reshape(n, 15)[
        t[:, None] + np.arange(-59, 1)[None, :]
    ].astype(np.float32)

    start = time.perf_counter()

    survival_p = predict_risk(
        survival,
        windows,
        s
    )

    latency_rows.append({
        "episode_id": episode_id,
        "model": "survival",
        "device": "cpu",
        "scope": "predictor_batch",
        "samples": len(y),
        "elapsed_ms":
            (time.perf_counter() - start) * 1000
    })

    frame = pd.DataFrame({
        "episode_id": episode_id,
        "parent_episode_id": parent,
        "fault_family": family,
        "frame_index": t,
        "sensor_index": s,
        "target": y,
        "observable_aligned": aligned[t, s],
        "short_history": p_short[eligible],
        "proposed_v1": p_v1[eligible],
        "proposed_v2": p_v2[eligible],
        "proposed_v3": p_v3[eligible],
        "proposed_v4_raw": p_v4_raw[eligible],
        "proposed_v4": p_v4[eligible],
        "survival": np.asarray(survival_p).reshape(-1),
        "training_prior": float(v4["training_prior"])
    })

    dataset = TensorDataset(
        torch.from_numpy(windows),
        torch.as_tensor(s, dtype=torch.long),
        torch.as_tensor(y, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False
    )

    for name, models in neural_models.items():

        probabilities = []

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        for seed, model in zip(
            [42, 43, 44, 45, 46],
            models
        ):

            p, y_check = predict_probabilities(
                model,
                loader,
                device
            )

            p = np.asarray(p).reshape(-1)

            np.testing.assert_array_equal(
                np.asarray(y_check).reshape(-1),
                y
            )

            probabilities.append(p)

            frame[f"{name}_seed_{seed}"] = p

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        frame[name] = np.mean(
            probabilities,
            axis=0
        )

        latency_rows.append({
            "episode_id": episode_id,
            "model": name,
            "device": str(device),
            "scope": "five_seed_ensemble_batch",
            "samples": len(y),
            "elapsed_ms": elapsed_ms
        })

    prediction_parts.append(frame)

    def expand(p):

        risk = np.full(
            (n, 3),
            np.nan
        )

        risk[59:] = p.reshape(-1, 3)

        return risk

    episode = {
        "episode_id": episode_id,
        "parent_episode_id": parent,
        "scenario": family,
        "active": active,
        "onset": onset,
        "observed": observable_faults(x),
        "short_history": expand(p_short),
        "proposed_v1": expand(p_v1),
        "proposed_v3": expand(p_v3),
        "v4": expand(p_v4)
    }

    for name, policy in policies.items():

        result = replay(episode, policy)

        result["policy"] = name

        recovery_rows.append(result)

    print(
        f"[PASS] {number}/120",
        episode_id,
        "| Targets:", len(y),
        "| Positive:", int(y.sum()),
        flush=True
    )

manifest = pd.DataFrame(manifest_rows)

assert len(manifest) == 120

assert manifest["episode_id"].is_unique

assert manifest["parent_episode_id"].nunique() == 30

manifest.to_csv(
    DATA / "dataset_manifest.csv",
    index=False
)

predictions = pd.concat(
    prediction_parts,
    ignore_index=True
)

assert not predictions.duplicated([
    "episode_id",
    "frame_index",
    "sensor_index"
]).any()

models = [
    "training_prior",
    "short_history",
    "proposed_v1",
    "proposed_v2",
    "proposed_v3",
    "gru",
    "tcn",
    "transformer",
    "survival",
    "proposed_v4_raw",
    "proposed_v4"
]

for model in models:

    p = predictions[model].to_numpy()

    assert np.isfinite(p).all(), model

    assert ((p >= 0) & (p <= 1)).all(), model

predictions.to_csv(
    OUT / "matched_predictions.csv.gz",
    index=False,
    compression="gzip"
)

assert len(predictions) == int(
    manifest["eligible_targets"].sum()
)

print("===== MATCHED INDEPENDENT PREDICTION RESULTS =====")

def ece(y, p):

    bins = np.minimum(
        (p * 10).astype(int),
        9
    )

    error = 0.0

    for b in range(10):

        mask = bins == b

        if mask.any():

            error += mask.mean() * abs(
                y[mask].mean() -
                p[mask].mean()
            )

    return float(error)

metric_rows = []

populations = {
    "ground_truth_eligible": predictions,

    "observable_aligned": predictions[
        predictions["observable_aligned"]
    ]
}

for population, table in populations.items():

    subsets = [
        ("pooled", table)
    ]

    subsets.extend(
        table.groupby("fault_family")
    )

    for family, group in subsets:

        y = group["target"].to_numpy()

        if len(np.unique(y)) != 2:
            continue

        for model in models:

            p = group[model].to_numpy()

            d = p >= 0.5

            metric_rows.append({
                "population": population,
                "fault_family": family,
                "model": model,
                "targets": len(y),
                "positive_rate": y.mean(),
                "average_precision":
                    average_precision_score(y, p),
                "roc_auc": roc_auc_score(y, p),
                "brier_score":
                    brier_score_loss(y, p),
                "log_loss":
                    log_loss(y, np.clip(p, 1e-6, 1-1e-6)),
                "ece_10_bins": ece(y, p),
                "accuracy_at_0_5":
                    accuracy_score(y, d),
                "precision_at_0_5":
                    precision_score(y, d, zero_division=0),
                "recall_at_0_5":
                    recall_score(y, d, zero_division=0),
                "f1_at_0_5":
                    f1_score(y, d, zero_division=0)
            })

metrics = pd.DataFrame(metric_rows)

metrics.to_csv(
    OUT / "prediction_comparison.csv",
    index=False
)

pooled = metrics[
    (metrics["population"] == "ground_truth_eligible")
    & (metrics["fault_family"] == "pooled")
].sort_values(
    "average_precision",
    ascending=False
)

print(
    pooled[[
        "model",
        "targets",
        "positive_rate",
        "average_precision",
        "roc_auc",
        "brier_score",
        "f1_at_0_5"
    ]].round(5).to_string(index=False)
)

print("===== OFFLINE RECOVERY POLICY RESULTS =====")

recovery = pd.DataFrame(recovery_rows)

assert len(recovery) == 480

recovery.to_csv(
    OUT / "episode_recovery_results.csv",
    index=False
)

comparison = recovery.groupby(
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
    comparison["normal_frames"] /
    comparison["frames"]
)

comparison["fallback_rate"] = (
    comparison["fallback_frames"] /
    comparison["frames"]
)

comparison["premature_rate"] = (
    comparison["premature"] /
    comparison["evaluable"].replace(0, np.nan)
)

comparison["cost"] = (
    5 * comparison["unsafe"] +
    20 * comparison["premature"] +
    0.1 * comparison["withheld"]
)

comparison.to_csv(
    OUT / "recovery_comparison.csv",
    index=False
)

print(
    comparison.round(6).to_string(index=False)
)

latency = pd.DataFrame(latency_rows)

latency.to_csv(
    OUT / "batch_latency_measurements.csv",
    index=False
)

latency_summary = latency.groupby(
    ["model", "device", "scope"],
    as_index=False
)[["samples", "elapsed_ms"]].sum()

latency_summary["amortized_ms_per_target"] = (
    latency_summary["elapsed_ms"] /
    latency_summary["samples"]
)

latency_summary.to_csv(
    OUT / "batch_latency_summary.csv",
    index=False
)

print("===== FINAL RESEARCH INTEGRITY =====")

verify_hashes(protected)
verify_hashes(frozen)
verify_hashes(input_hashes)

for entry in manifest_rows:

    assert sha(
        ROOT / entry["observation_path"]
    ) == entry["observation_sha256"]

    assert sha(
        ROOT / entry["label_path"]
    ) == entry["label_sha256"]

print("[PASS] Previous research artifacts unchanged")
print("[PASS] Frozen models unchanged")
print("[PASS] Raw telemetry and schedules unchanged")

scores = pooled.set_index("model")

reference_ap = float(
    scores.loc["short_history", "average_precision"]
)

v4_ap = float(
    scores.loc["proposed_v4_raw", "average_precision"]
)

report = {
    "completed_implementation_step": "72C",
    "independent_parent_episodes": 30,
    "derived_fault_episodes": 120,
    "raw_control_frames": 36000,
    "derived_sensor_observations": 432000,
    "matched_prediction_targets": len(predictions),
    "positive_prediction_targets":
        int(predictions["target"].sum()),
    "observable_aligned_targets":
        int(predictions["observable_aligned"].sum()),
    "neural_checkpoints_verified": 15,
    "offline_recovery_replays": 480,
    "primary_baseline": "short_history",
    "primary_v4_predictor": "proposed_v4_raw",
    "baseline_average_precision": reference_ap,
    "v4_average_precision": v4_ap,
    "ap_difference_percentage_points":
        100 * (v4_ap - reference_ap),
    "point_estimate_improved": v4_ap > reference_ap,
    "statistical_significance_test_pending": True,
    "model_retraining_performed": False,
    "test_based_threshold_selection": False,
    "f1_comparison_threshold": 0.5,
    "original_artifacts_preserved": True,
    "frozen_artifacts_preserved": True,
    "input_evidence_preserved": True,
    "recovery_evaluation_type": "offline_matched_replay",
    "new_closed_loop_vehicle_trials": False,
    "real_world_safety_certified": False,
    "execution_seconds":
        round(time.perf_counter() - started, 2),
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("=" * 65)
print("STEP 72C INDEPENDENT EVALUATION COMPLETED")
print("=" * 65)
