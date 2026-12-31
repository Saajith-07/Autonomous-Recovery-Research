import ast
import copy
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss
)

from recurrence_memory import (
    observable_faults,
    build_features
)

from recovery_supervisor import RecoverySupervisor

from robust_recurrence import RobustRecurrencePredictor

ROOT = Path.cwd()

DATA = ROOT / "Datasets/processed/research_dataset"
RAW = ROOT / "Datasets/raw/final_independent"
PROCESSED = ROOT / "Datasets/processed/final_independent"
OUT = ROOT / "Results/final_independent"

HISTORY = 60
HORIZON = 20
RECOVERY = 5

SENSORS = ["camera", "lidar", "radar"]

SCENARIOS = [
    "recurrent_failure",
    "unseen_fault_process",
    "novel_shared_burst",
    "novel_memoryless"
]

MODEL_PATHS = {
    "short_history": (
        ROOT / "Models/baseline_prediction/"
        "gradient_boosting.joblib"
    ),

    "original_full": (
        ROOT / "Models/proposed/"
        "history_aware_recurrence.joblib"
    ),

    "selected_compact": (
        ROOT / "Models/robust/"
        "robust_recurrence.joblib"
    )
}

FREEZE = OUT / "frozen_protocol.json"


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def extract_functions(path, names, namespace):

    tree = ast.parse(
        Path(path).read_text()
    )

    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]

    assert {
        x.name for x in functions
    } == set(names)

    module = ast.Module(
        body=functions,
        type_ignores=[]
    )

    exec(
        compile(module, str(path), "exec"),
        namespace
    )

    return namespace


definitions = extract_functions(
    ROOT / "Scripts/prepare_research_dataset.py",
    ["create_schedule", "make_labels"],
    {
        "np": np,
        "HISTORY": HISTORY,
        "HORIZON": HORIZON,
        "RECOVERY": RECOVERY
    }
)

make_labels = definitions["make_labels"]
create_schedule = definitions["create_schedule"]

replay = extract_functions(
    ROOT / "Scripts/validate_recovery_framework.py",
    ["replay"],
    {
        "np": np,
        "RecoverySupervisor": RecoverySupervisor,
        "HORIZON": HORIZON
    }
)["replay"]

short_artifact = joblib.load(
    MODEL_PATHS["short_history"]
)

full_artifact = joblib.load(
    MODEL_PATHS["original_full"]
)

compact = RobustRecurrencePredictor(
    MODEL_PATHS["selected_compact"]
)

thresholds = {
    "short_history": float(
        short_artifact["threshold"]
    ),

    "original_full": float(
        full_artifact["threshold"]
    ),

    "selected_compact": float(
        compact.threshold
    )
}

scaler = json.loads(
    (DATA / "training_scaler.json").read_text()
)


def predict_risks(x):

    n = len(x)

    t = np.repeat(
        np.arange(HISTORY - 1, n),
        3
    )

    s = np.tile(
        np.arange(3),
        n - HISTORY + 1
    )

    X = build_features(
        x, t, s,
        include_memory=True
    )

    assert X.shape == (len(t), 160)

    probabilities = {
        "short_history":
            short_artifact["model"].predict_proba(
                X[:, :102]
            )[:, 1],

        "original_full":
            full_artifact["model"].predict_proba(
                X
            )[:, 1],

        "selected_compact":
            compact.predict_proba(X)[:, 1]
    }

    risks = {}

    for name, p in probabilities.items():

        assert np.isfinite(p).all()

        result = np.full(
            (n, 3), np.nan
        )

        result[t, s] = p

        risks[name] = result

    return risks


def recovery_episode(
    x, active, onset, risks, entry
):

    future = np.zeros_like(
        active, dtype=bool
    )

    for offset in range(1, HORIZON + 1):

        future[:-offset] |= onset[offset:]

    return {
        "episode_id": entry["episode_id"],

        "parent_episode_id":
            entry["parent_episode_id"],

        "scenario": entry["scenario"],

        "faults": observable_faults(x),

        "active": active,

        "future": future,

        "short_risks":
            risks["short_history"],

        "proposed_risks":
            risks["original_full"],

        "compact_risks":
            risks["selected_compact"]
    }


def compact_replay(episode, threshold):

    alternative = dict(episode)

    alternative["proposed_risks"] = (
        episode["compact_risks"]
    )

    result = replay(
        alternative,
        "proposed_risk_aware",
        5,
        threshold
    )

    result["policy"] = (
        "compact_risk_aware"
    )

    return result


def protocol_hashes():

    paths = list(MODEL_PATHS.values())

    paths += [
        DATA / "training_scaler.json",
        ROOT / "Configs/recovery_policy.json",
        ROOT / "Scripts/recurrence_memory.py",
        ROOT / "Scripts/recovery_supervisor.py",
        ROOT / "Scripts/robust_recurrence.py",
        ROOT / "Scripts/prepare_research_dataset.py",
        ROOT / "Scripts/validate_recovery_framework.py",
        ROOT / "Scripts/collect_final_episode.py",
        ROOT / "Scripts/final_independent_evaluation.py"
    ]

    return {
        str(p.relative_to(ROOT)): sha256(p)
        for p in paths
    }


def freeze_protocol():

    if FREEZE.exists():

        protocol = json.loads(
            FREEZE.read_text()
        )

        assert protocol["artifact_hashes"] == (
            protocol_hashes()
        )

        print("[PASS] Existing frozen protocol preserved")
        return

    # Freeze before any final raw episodes exist.

    assert not list(
        RAW.glob("*/sensor_telemetry.csv")
    ), "Fresh test data already exists before protocol freeze"

    manifest = pd.read_csv(
        DATA / "dataset_manifest.csv"
    )

    validation = manifest[
        manifest.split == "validation"
    ]

    assert len(validation) == 48

    print("\n===== VALIDATION RECOVERY POLICY TUNING =====")

    episodes = []

    for index, entry in enumerate(
        validation.to_dict("records"), 1
    ):

        with np.load(
            entry["observation_path"],
            allow_pickle=False
        ) as f:

            x = f["x"]

        with np.load(
            entry["label_path"],
            allow_pickle=False
        ) as f:

            active = f["failure_active"]
            onset = f["failure_onset"]

        risks = predict_risks(x)

        episodes.append(
            recovery_episode(
                x, active, onset,
                risks, entry
            )
        )

        if index % 8 == 0:

            print(
                "Validation episodes:",
                index, "/ 48"
            )

    candidate_rows = []

    for threshold in [
        0.1, 0.2, 0.3, 0.4,
        0.5, 0.6, 0.8, 1.0
    ]:

        rows = [
            compact_replay(ep, threshold)
            for ep in episodes
        ]

        cost = sum(
            r["cost"] for r in rows
        )

        candidate_rows.append({
            "threshold": threshold,
            "cost": cost
        })

        print(
            "Threshold:", threshold,
            "| Cost:", round(cost, 4)
        )

    candidates = pd.DataFrame(
        candidate_rows
    ).sort_values(
        ["cost", "threshold"]
    )

    selected = float(
        candidates.iloc[0].threshold
    )

    candidates.to_csv(
        OUT / "compact_policy_validation.csv",
        index=False
    )

    policies = json.loads(
        (
            ROOT /
            "Configs/recovery_policy.json"
        ).read_text()
    )["policies"]

    policies["compact_risk_aware"] = {
        "dwell_frames": 5,
        "risk_threshold": selected
    }

    maps = [
        "Town01", "Town02", "Town03",
        "Town04", "Town05"
    ]

    weather = [
        "ClearNoon",
        "HardRainSunset"
    ]

    plan = []

    for i, town in enumerate(maps):

        for j, condition in enumerate(weather):

            seed = 101 + i * 2 + j

            plan.append({
                "episode_id": (
                    "final_" + town + "_"
                    + condition + "_" + str(seed)
                ),

                "map": town,
                "weather": condition,
                "seed": seed,
                "frames": 1200
            })

    protocol = {
        "selection_split": "validation",

        "prediction_thresholds": thresholds,

        "recovery_policies": policies,

        "episode_plan": plan,

        "fault_scenarios": SCENARIOS,

        "fault_seed_rule":
            "sha256(final-v1|episode_id|scenario)",

        "primary_comparison":
            "compact versus original full on pooled novel scenarios",

        "primary_metric":
            "average_precision",

        "recovery_cost_weights": {
            "unsafe_trusted_frame": 5.0,
            "premature_restoration": 20.0,
            "healthy_withheld_frame": 0.1
        },

        "bootstrap_replicates": 500,

        "bootstrap_unit": "parent_episode_id",

        "artifact_hashes": protocol_hashes()
    }

    FREEZE.write_text(
        json.dumps(protocol, indent=4)
    )

    pd.DataFrame(plan).to_csv(
        OUT / "fresh_episode_manifest.csv",
        index=False
    )

    print(
        "[PASS] Compact policy threshold frozen:",
        selected
    )

    print("[PASS] All experimental settings frozen")
    print("[PASS] No final test data accessed")


def novel_schedule(n, scenario, rng):

    severity = np.zeros(
        (n, 3), dtype=np.float32
    )

    mode = np.zeros(
        (n, 3), dtype=np.int8
    )

    if scenario == "novel_shared_burst":

        start = int(
            rng.integers(70, 150)
        )

        while start < n - 45:

            duration = int(
                rng.integers(10, 35)
            )

            affected = rng.choice(
                3,
                size=int(rng.integers(1, 4)),
                replace=False
            )

            for j in affected:

                begin = min(
                    n,
                    start + int(rng.integers(0, 8))
                )

                end = min(
                    n, begin + duration
                )

                if rng.random() < 0.5:

                    mode[begin:end, j] = 1
                    severity[begin:end, j] = 1.0

                else:

                    mode[begin:end, j] = 2

                    severity[begin:end, j] = (
                        rng.uniform(
                            0.55, 0.95,
                            end - begin
                        )
                    )

            gap = (
                int(rng.integers(8, 26))
                if rng.random() < 0.65
                else int(rng.integers(80, 180))
            )

            start += duration + 8 + gap

    elif scenario == "novel_memoryless":

        for j in range(3):

            start = int(
                rng.integers(70, 160)
            )

            while start < n - 45:

                duration = int(
                    rng.integers(3, 20)
                )

                end = min(
                    n, start + duration
                )

                mode[start:end, j] = 1

                severity[start:end, j] = 1.0

                gap = 5 + int(
                    rng.geometric(0.025)
                )

                start = end + gap

    else:

        return create_schedule(
            n, scenario, rng
        )

    return severity, mode


def make_observations(source, severity, mode):

    n = len(source)

    x = np.zeros(
        (n, 3, 5),
        dtype=np.float32
    )

    natural_missing = np.zeros(
        (n, 3), dtype=bool
    )

    speed = (
        source.speed_kmh.to_numpy()
        - scaler["speed"]["median"]
    ) / scaler["speed"]["scale"]

    for j, sensor in enumerate(SENSORS):

        received = source[
            sensor + "_received"
        ].to_numpy(
            dtype=np.float32,
            copy=True
        )

        quality = source[
            sensor + "_quality"
        ].to_numpy(
            dtype=float,
            copy=True
        )

        raw_bytes = source[
            sensor + "_raw_bytes"
        ].to_numpy(
            dtype=float,
            copy=True
        )

        valid = (
            received.astype(bool)
            &
            source[
                sensor + "_finite"
            ].fillna(0).to_numpy().astype(bool)
            &
            np.isfinite(quality)
        )

        natural_missing[:, j] = received == 0

        dropout = mode[:, j] == 1
        degraded = mode[:, j] == 2

        received[dropout] = 0

        valid[dropout] = False

        quality[dropout] = np.nan

        raw_bytes[dropout] = 0

        quality[degraded] *= (
            1.0 -
            0.8 * severity[degraded, j]
        )

        if sensor != "camera":

            quality[degraded] = np.floor(
                quality[degraded]
            )

            raw_bytes[degraded] = (
                quality[degraded] * 16
            )

        params = scaler[
            "sensor_parameters"
        ][sensor]

        nq = (
            np.log1p(quality)
            - params["quality"]["median"]
        ) / params["quality"]["scale"]

        nb = (
            np.log1p(raw_bytes)
            - params["bytes"]["median"]
        ) / params["bytes"]["scale"]

        nq[~valid] = 0.0
        nb[~valid] = 0.0

        x[:, j, 0] = received
        x[:, j, 1] = nb
        x[:, j, 2] = nq
        x[:, j, 3] = valid
        x[:, j, 4] = speed

    assert np.isfinite(x).all()

    return x, natural_missing


def prediction_metrics(df):

    y = df.target.to_numpy()

    p = df.probability.to_numpy()

    d = df.prediction.to_numpy()

    assert len(np.unique(y)) == 2

    return {
        "samples": len(y),

        "positive_targets": int(y.sum()),

        "accuracy": accuracy_score(y, d),

        "precision": precision_score(
            y, d, zero_division=0
        ),

        "recall": recall_score(
            y, d, zero_division=0
        ),

        "f1": f1_score(
            y, d, zero_division=0
        ),

        "average_precision":
            average_precision_score(y, p),

        "roc_auc": roc_auc_score(y, p),

        "brier_score":
            brier_score_loss(y, p)
    }


def evaluate():

    assert FREEZE.exists()

    protocol = json.loads(
        FREEZE.read_text()
    )

    assert protocol["artifact_hashes"] == (
        protocol_hashes()
    )

    old_manifest = pd.read_csv(
        ROOT / "Configs/episode_manifest.csv"
    )

    old_seeds = set(
        old_manifest.seed
    )

    assert old_seeds.isdisjoint(
        {
            row["seed"]
            for row in protocol["episode_plan"]
        }
    )

    prediction_rows = []
    recovery_rows = []
    dataset_rows = []
    collection_rows = []

    for source_index, entry in enumerate(
        protocol["episode_plan"], 1
    ):

        parent = entry["episode_id"]

        folder = RAW / parent

        report = json.loads(
            (folder / "results.json").read_text()
        )

        path = folder / "sensor_telemetry.csv"

        source = pd.read_csv(path).sort_values(
            "step"
        ).reset_index(drop=True)

        assert report["all_passed"]
        assert len(source) == 1200
        assert source.frame.is_unique

        assert source.step.tolist() == list(
            range(1200)
        )

        assert source.episode_id.eq(parent).all()
        assert source.seed.eq(entry["seed"]).all()

        assert source.weather.eq(
            entry["weather"]
        ).all()

        assert source["map"].str.endswith(
            entry["map"]
        ).all()

        assert source.injected_fault.eq(0).all()

        collection_rows.append({
            **entry,
            "csv_sha256": sha256(path),
            "collision_callbacks":
                report["collision_count"],
            "distance_m":
                report["distance_travelled_m"],
            "synchronization_rate":
                report["synchronization_rate"]
        })

        print(
            "\nParent episode:",
            source_index, "/ 10",
            "|", parent
        )

        for scenario in SCENARIOS:

            episode_id = (
                parent + "__" + scenario
            )

            seed = int.from_bytes(
                hashlib.sha256(
                    (
                        "final-v1|" +
                        parent + "|" + scenario
                    ).encode()
                ).digest()[:8],
                "little"
            )

            rng = np.random.default_rng(seed)

            severity, mode = novel_schedule(
                len(source), scenario, rng
            )

            active, onset, eligible, target = (
                make_labels(severity)
            )

            x, natural_missing = (
                make_observations(
                    source, severity, mode
                )
            )

            destination = (
                PROCESSED / episode_id
            )

            destination.mkdir(
                parents=True,
                exist_ok=True
            )

            np.savez_compressed(
                destination / "observations.npz",
                x=x
            )

            np.savez_compressed(
                destination / "labels.npz",
                severity=severity,
                fault_mode=mode,
                failure_active=active,
                failure_onset=onset,
                recurrence_target=target,
                recovery_eligible=eligible,
                natural_missing=natural_missing
            )

            risks = predict_risks(x)

            t, s = np.where(target >= 0)

            y = target[t, s]

            dataset_rows.append({
                "episode_id": episode_id,
                "parent_episode_id": parent,
                "scenario": scenario,
                "map": entry["map"],
                "weather": entry["weather"],
                "fault_seed": str(seed),
                "frames": len(x),
                "sensor_observations": x.shape[0] * 3,
                "eligible_targets": len(y),
                "positive_targets": int(y.sum())
            })

            for model, probabilities in risks.items():

                p = probabilities[t, s]

                assert np.isfinite(p).all()

                threshold = thresholds[model]

                prediction_rows.append(
                    pd.DataFrame({
                        "model": model,
                        "episode_id": episode_id,
                        "parent_episode_id": parent,
                        "scenario": scenario,
                        "map": entry["map"],
                        "weather": entry["weather"],
                        "frame_index": t,
                        "sensor_index": s,
                        "target": y,
                        "probability": p,
                        "threshold": threshold,
                        "prediction": (
                            p >= threshold
                        ).astype(np.int8)
                    })
                )

            ep = recovery_episode(
                x, active, onset, risks,
                {
                    "episode_id": episode_id,
                    "parent_episode_id": parent,
                    "scenario": scenario
                }
            )

            for policy, config in protocol[
                "recovery_policies"
            ].items():

                if policy == "compact_risk_aware":

                    row = compact_replay(
                        ep,
                        config["risk_threshold"]
                    )

                else:

                    row = replay(
                        ep,
                        policy,
                        config["dwell_frames"],
                        config["risk_threshold"]
                    )

                recovery_rows.append(row)

            print(
                "[PASS]", scenario,
                "| Targets:", len(y),
                "| Positive:", int(y.sum())
            )

    collection = pd.DataFrame(collection_rows)
    dataset = pd.DataFrame(dataset_rows)

    predictions = pd.concat(
        prediction_rows,
        ignore_index=True
    )

    recovery = pd.DataFrame(
        recovery_rows
    )

    assert len(collection) == 10
    assert len(dataset) == 40
    assert len(recovery) == 240

    assert dataset.sensor_observations.sum() == (
        144000
    )

    collection.to_csv(
        OUT / "collection_summary.csv",
        index=False
    )

    dataset.to_csv(
        OUT / "dataset_manifest.csv",
        index=False
    )

    predictions.to_csv(
        OUT / "predictions.csv.gz",
        index=False,
        compression="gzip"
    )

    recovery.to_csv(
        OUT / "recovery_episodes.csv",
        index=False
    )

    print("\n===== FINAL PREDICTION COMPARISON =====")

    metrics_rows = []

    for (scenario, model), group in predictions.groupby(
        ["scenario", "model"]
    ):

        metrics_rows.append({
            "scenario": scenario,
            "model": model,
            **prediction_metrics(group)
        })

    novel = predictions[
        predictions.scenario.str.startswith("novel_")
    ]

    for model, group in novel.groupby("model"):

        metrics_rows.append({
            "scenario": "novel_pooled",
            "model": model,
            **prediction_metrics(group)
        })

    metrics_df = pd.DataFrame(metrics_rows)

    metrics_df.to_csv(
        OUT / "prediction_metrics.csv",
        index=False
    )

    print(
        metrics_df.round(4)
        .to_string(index=False)
    )

    print("\n===== FINAL RECOVERY COMPARISON =====")

    columns = [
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
        ["scenario", "policy"],
        as_index=False
    )[columns].sum()

    novel_recovery = recovery[
        recovery.scenario.str.startswith("novel_")
    ].groupby(
        "policy",
        as_index=False
    )[columns].sum()

    novel_recovery["scenario"] = "novel_pooled"

    recovery_summary = pd.concat(
        [recovery_summary, novel_recovery],
        ignore_index=True
    )

    recovery_summary[
        "premature_restoration_rate"
    ] = (
        recovery_summary.premature_restorations
        /
        recovery_summary.evaluable_restorations.replace(
            0, np.nan
        )
    )

    recovery_summary[
        "normal_operation_rate"
    ] = (
        recovery_summary.normal_frames
        /
        (
            recovery_summary.normal_frames
            + recovery_summary.degraded_frames
            + recovery_summary.fallback_frames
        )
    )

    recovery_summary.to_csv(
        OUT / "recovery_summary.csv",
        index=False
    )

    print(
        recovery_summary.round(4)
        .to_string(index=False)
    )

    print("\n===== INDEPENDENT PAIRED BOOTSTRAP =====")

    keys = [
        "episode_id",
        "parent_episode_id",
        "frame_index",
        "sensor_index"
    ]

    rng = np.random.default_rng(3401)

    bootstrap_rows = []

    for reference in [
        "original_full",
        "short_history"
    ]:

        a = novel[
            novel.model == "selected_compact"
        ]

        b = novel[
            novel.model == reference
        ]

        paired = a.merge(
            b,
            on=keys,
            suffixes=("_a", "_b"),
            validate="one_to_one"
        ).reset_index(drop=True)

        assert len(paired) == len(a) == len(b)

        assert np.array_equal(
            paired.target_a,
            paired.target_b
        )

        groups = [
            group.index.to_numpy()
            for _, group in paired.groupby(
                "parent_episode_id"
            )
        ]

        assert len(groups) == 10

        y = paired.target_a.to_numpy()

        pa = paired.probability_a.to_numpy()

        pb = paired.probability_b.to_numpy()

        differences = []

        for _ in range(500):

            sampled = rng.integers(
                0,
                len(groups),
                len(groups)
            )

            indices = np.concatenate([
                groups[i] for i in sampled
            ])

            if len(np.unique(y[indices])) < 2:
                continue

            differences.append(
                average_precision_score(
                    y[indices], pa[indices]
                )
                -
                average_precision_score(
                    y[indices], pb[indices]
                )
            )

        observed = (
            average_precision_score(y, pa)
            -
            average_precision_score(y, pb)
        )

        lo, hi = np.percentile(
            differences, [2.5, 97.5]
        )

        bootstrap_rows.append({
            "comparison":
                "selected_compact_vs_" + reference,
            "scenario": "novel_pooled",
            "parent_episodes": len(groups),
            "ap_difference": observed,
            "ci_lower": lo,
            "ci_upper": hi
        })

    bootstrap_df = pd.DataFrame(
        bootstrap_rows
    )

    bootstrap_df.to_csv(
        OUT / "prediction_bootstrap.csv",
        index=False
    )

    print(
        bootstrap_df.round(4)
        .to_string(index=False)
    )

    print("\n===== FINAL INTEGRITY CHECK =====")

    assert protocol["artifact_hashes"] == (
        protocol_hashes()
    )

    report = {
        "fresh_parent_episodes": len(collection),

        "derived_experiments": len(dataset),

        "sensor_observations": int(
            dataset.sensor_observations.sum()
        ),

        "prediction_targets_per_model": int(
            dataset.eligible_targets.sum()
        ),

        "prediction_models": 3,

        "recovery_policies": 6,

        "recovery_experiments": len(recovery),

        "collision_affected_parents": int(
            collection.collision_callbacks.gt(0).sum()
        ),

        "fresh_driving_seeds": True,

        "original_models_preserved": True,

        "normalization_refitted": False,

        "test_based_policy_tuning": False,

        "fault_injection":
            "synthetic_telemetry_level",

        "closed_loop_vehicle_control":
            False,

        "all_checks_passed": True
    }

    (OUT / "final_verification.json").write_text(
        json.dumps(report, indent=4)
    )

    print(json.dumps(report, indent=4))

    print(
        "\nALL FINAL INDEPENDENT EVALUATION CHECKS PASSED"
    )


if sys.argv[1] == "freeze":

    freeze_protocol()

elif sys.argv[1] == "evaluate":

    evaluate()

else:

    raise ValueError(
        "Expected freeze or evaluate"
    )
