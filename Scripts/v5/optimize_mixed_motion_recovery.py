import sys
import json
import hashlib
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.special import expit

ROOT = Path.cwd()

for folder in ["Scripts", "Scripts/v3", "Scripts/v4"]:

    sys.path.insert(0, str(ROOT / folder))

from recurrence_memory import observable_faults

from recurrence_hazard_features import (
    encode_features,
    feature_names
)

from recovery_supervisor import RecoverySupervisor

OUT = ROOT / "Results/v5/mixed_motion_recovery"

EVALUATION = ROOT / "Results/v5/mixed_motion_evaluation"

SENSORS = ["camera", "lidar", "radar"]

SOURCES = {
    "original":
        ROOT / "Datasets/processed/research_dataset/dataset_manifest.csv",

    "v2_augmented":
        ROOT / "Datasets/processed/v2_augmentation/augmentation_manifest.csv",

    "v4_diverse":
        ROOT / "Datasets/processed/v4/diverse_faults/dataset_manifest.csv",

    "v5_mixed_motion":
        ROOT / "Datasets/processed/v5/mixed_motion_faults/dataset_manifest.csv"
}

def load(path):

    return json.loads(path.read_text())


def save(path, payload):

    path.write_text(
        json.dumps(payload, indent=4, allow_nan=False)
    )


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def verify(inventory):

    for path, expected in inventory.items():

        assert sha(ROOT / path) == expected, path


def calibrate(p, config):

    p = np.asarray(p, dtype=float)

    if config["method"] == "identity":

        return p.copy()

    assert config["method"] == "platt"

    p = np.clip(p, 1e-6, 1 - 1e-6)

    return expit(
        config["coefficient"] * np.log(p / (1 - p))
        + config["intercept"]
    )


started = time.perf_counter()

OUT.mkdir(parents=True, exist_ok=True)

assert not (
    OUT / "verification.json"
).exists(), "Recovery evaluation already completed"

print("===== PROTECTED RESEARCH VERIFICATION =====")

protected = load(
    ROOT / "Results/v4/protocol/protected_artifacts.json"
)

frozen = load(
    ROOT / "Results/v4/independent_protocol/frozen_artifacts.json"
)

previous = load(
    EVALUATION / "source_hashes.json"
)

mixed_sources = load(
    ROOT / "Results/v5/mixed_motion_dataset/source_hashes.json"
)

verify(protected)
verify(frozen)
verify(previous)
verify(mixed_sources)

selection = load(
    EVALUATION / "selected_candidate.json"
)

assert selection["development_gate_passed"]

assert selection["selected_candidate"] == "v5_combined"

v4_path = ROOT / "Models/v4/selected_predictor.joblib"

v5_path = ROOT / selection["candidate_checkpoint"]

assert sha(v5_path) == selection["candidate_sha256"]

v4 = joblib.load(v4_path)

v5 = joblib.load(v5_path)

names = list(feature_names("target_cross"))

for model in [v4, v5]:

    assert model["variant"] == "target_cross"

    assert list(model["feature_names"]) == names

v4_calibration_path = ROOT / "Models/v4/calibration.json"

v5_calibration_path = ROOT / selection["calibration_path"]

v4_calibration = load(v4_calibration_path)

v5_calibration = load(v5_calibration_path)

assert v5_calibration["model_sha256"] == sha(v5_path)

parent_folds = load(
    EVALUATION / "parent_folds.json"
)

print("[PASS] Selected predictor and calibrators verified")

print("===== FREEZING RECOVERY CANDIDATES =====")

candidates = {
    "frozen_v4": {
        "risk_source": "v4",
        "dwell_frames": 5,
        "risk_threshold": 0.20
    }
}

settings = [
    (5, 0.15),
    (5, 0.20),
    (5, 0.25),
    (8, 0.15),
    (8, 0.20),
    (8, 0.25),
    (10, 0.20),
    (10, 0.25),
    (10, 0.30)
]

for dwell, threshold in settings:

    name = f"v5_d{dwell}_r{threshold:.2f}"

    candidates[name] = {
        "risk_source": "v5",
        "dwell_frames": dwell,
        "risk_threshold": threshold
    }

protocol = {
    "step": "88F",
    "baseline": "frozen_v4",
    "candidates": candidates,
    "minimum_fallback_rate_reduction": 0.005,
    "unsafe_frames_must_not_increase": True,
    "parent_unsafe_constraint": True,
    "fault_domain_unsafe_constraint": True,
    "normal_operation_must_not_decrease": True,
    "healthy_withholding_must_not_increase": True,
    "premature_restoration_count_must_not_increase": True,
    "premature_restoration_rate_must_not_increase": True,
    "fallback_must_not_increase_in_either_broad_domain": True,
    "v5_calibration": "parent_heldout",
    "scope": "development_offline_replay",
    "independent_test_used": False,
    "deployment_approved": False
}

save(
    OUT / "recovery_protocol.json",
    protocol
)

snapshot = {}

for path in list(SOURCES.values()) + [
    v4_path,
    v5_path,
    v4_calibration_path,
    v5_calibration_path,
    EVALUATION / "parent_folds.json",
    EVALUATION / "selected_candidate.json",
    EVALUATION / "verification.json",
    EVALUATION / "matched_validation_predictions.csv.gz",
    ROOT / "Scripts/recovery_supervisor.py"
]:

    snapshot[
        str(path.relative_to(ROOT))
    ] = sha(path)

print("===== LOADING MATCHED DEVELOPMENT EPISODES =====")

tables = []

for dataset, path in SOURCES.items():

    table = pd.read_csv(path)

    table = table[
        table["split"] == "validation"
    ].copy()

    table["dataset"] = dataset

    table["domain"] = (
        "mixed_motion"
        if dataset == "v5_mixed_motion"
        else "historical"
    )

    tables.append(table)

manifest = pd.concat(
    tables, ignore_index=True
)

assert len(manifest) == 224

assert manifest["episode_id"].is_unique

assert manifest["parent_episode_id"].nunique() == 16

matched = pd.read_csv(
    EVALUATION / "matched_validation_predictions.csv.gz",
    usecols=[
        "episode_id",
        "frame",
        "sensor_index",
        "frozen_v4",
        "v5_combined",
        "v5_combined_oof",
        "v4_deployment_calibrated"
    ]
)

assert len(matched) == 359569

matched_groups = {
    name: table
    for name, table in matched.groupby("episode_id")
}

def replay(entry, active, onset, observed, risk, policy):

    supervisor = RecoverySupervisor(
        dwell_frames=policy["dwell_frames"],
        risk_threshold=policy["risk_threshold"]
    )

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

    future = np.zeros_like(onset, dtype=bool)

    for lag in range(1, 21):

        future[:-lag] |= onset[lag:]

    for t in range(n):

        decision = supervisor.step(
            observed[t],
            risk[t]
        )

        q = decision["quarantined"]

        restored = decision["restored"]

        assert not np.any(
            observed[t] & ~q
        )

        assert not np.any(
            restored & observed[t]
        )

        if restored.any():

            assert np.isfinite(
                risk[t][restored]
            ).all()

            assert np.all(
                risk[t][restored]
                <= policy["risk_threshold"]
            )

        unsafe += int(
            (active[t] & ~q).sum()
        )

        withheld += int(
            (~active[t] & q).sum()
        )

        counts[decision["mode"]] += 1

        if t + 20 < n:

            evaluable += int(restored.sum())

            premature += int(
                (restored & future[t]).sum()
            )

    assert sum(counts.values()) == n

    assert premature <= evaluable

    return {
        "episode_id": entry["episode_id"],
        "parent_episode_id": entry["parent_episode_id"],
        "dataset": entry["dataset"],
        "domain": entry["domain"],
        "scenario": entry["scenario"],
        "frames": n,
        "unsafe": unsafe,
        "withheld": withheld,
        "premature": premature,
        "evaluable": evaluable,
        "normal_frames": counts["normal"],
        "degraded_frames": counts["degraded"],
        "fallback_frames": counts["fallback"]
    }


print("===== MATCHED RECOVERY REPLAY =====")

rows = []

verified_predictions = 0

for number, entry in enumerate(
    manifest.to_dict("records"), start=1
):

    op = ROOT / entry["observation_path"]

    lp = ROOT / entry["label_path"]

    if entry["dataset"] in [
        "v4_diverse",
        "v5_mixed_motion"
    ]:

        assert sha(op) == entry["observation_sha256"]

        assert sha(lp) == entry["label_sha256"]

    for path in [op, lp]:

        snapshot[
            str(path.relative_to(ROOT))
        ] = sha(path)

    with np.load(op, allow_pickle=False) as file:

        x = file["x"]

    with np.load(lp, allow_pickle=False) as file:

        active = file["failure_active"].astype(bool)

        onset = file["failure_onset"].astype(bool)

    n = len(x)

    assert n == 1200

    assert active.shape == onset.shape == (n, 3)

    observed = observable_faults(x)

    t = np.repeat(
        np.arange(59, n), 3
    )

    s = np.tile(
        np.arange(3), n - 59
    )

    features = encode_features(
        x, t, s, "target_cross"
    ).astype(np.float32)

    p4 = v4["model"].predict_proba(features)[:, 1]

    p5 = v5["model"].predict_proba(features)[:, 1]

    risk4 = np.full((n, 3), np.nan)

    risk5 = np.full((n, 3), np.nan)

    raw4 = np.full((n, 3), np.nan)

    raw5 = np.full((n, 3), np.nan)

    raw4[t, s] = p4

    raw5[t, s] = p5

    risk4[t, s] = calibrate(
        p4, v4_calibration
    )

    fold = str(
        parent_folds[entry["parent_episode_id"]]
    )

    for j, sensor in enumerate(SENSORS):

        mask = s == j

        config = v5_calibration["folds"][fold][sensor]

        risk5[t[mask], j] = calibrate(
            p5[mask], config
        )

    if entry["episode_id"] in matched_groups:

        expected = matched_groups[entry["episode_id"]]

        et = expected["frame"].to_numpy(dtype=int)

        es = expected["sensor_index"].to_numpy(dtype=int)

        for actual, column in [
            (raw4, "frozen_v4"),
            (raw5, "v5_combined"),
            (risk4, "v4_deployment_calibrated"),
            (risk5, "v5_combined_oof")
        ]:

            assert np.allclose(
                actual[et, es],
                expected[column].to_numpy(),
                rtol=0,
                atol=1e-10
            ), (entry["episode_id"], column)

        verified_predictions += len(expected)

    for name, policy in candidates.items():

        risk = (
            risk4
            if policy["risk_source"] == "v4"
            else risk5
        )

        result = replay(
            entry,
            active,
            onset,
            observed,
            risk,
            policy
        )

        result["policy"] = name

        rows.append(result)

    if number % 10 == 0:

        print(
            "Episodes:",
            number, "/", len(manifest),
            "| Replays:", len(rows),
            flush=True
        )

assert verified_predictions == 359569

print("[PASS] All validation probabilities reconstructed")

results = pd.DataFrame(rows)

assert len(results) == 2240

results.to_csv(
    OUT / "episode_recovery_results.csv",
    index=False
)

save(
    OUT / "source_hashes.json",
    snapshot
)

numeric = [
    "frames",
    "unsafe",
    "withheld",
    "premature",
    "evaluable",
    "normal_frames",
    "degraded_frames",
    "fallback_frames"
]

def summarize(keys):

    table = results.groupby(
        keys, as_index=False
    )[numeric].sum()

    table["normal_rate"] = (
        table["normal_frames"] / table["frames"]
    )

    table["fallback_rate"] = (
        table["fallback_frames"] / table["frames"]
    )

    table["premature_rate"] = (
        table["premature"]
        / table["evaluable"].replace(0, np.nan)
    )

    return table


comparison = summarize(["policy"])

broad = summarize(["policy", "domain"])

parent = summarize([
    "policy", "parent_episode_id"
])

fault_domain = summarize([
    "policy", "dataset", "scenario"
])

comparison.to_csv(
    OUT / "recovery_comparison.csv",
    index=False
)

broad.to_csv(
    OUT / "broad_domain_comparison.csv",
    index=False
)

parent.to_csv(
    OUT / "parent_recovery_comparison.csv",
    index=False
)

fault_domain.to_csv(
    OUT / "fault_domain_comparison.csv",
    index=False
)

reference = comparison[
    comparison["policy"] == "frozen_v4"
].iloc[0]

def grouped_constraint(table, name, keys, metric):

    baseline = table[
        table["policy"] == "frozen_v4"
    ].set_index(keys)[metric].sort_index()

    candidate = table[
        table["policy"] == name
    ].set_index(keys)[metric].sort_index()

    assert baseline.index.equals(candidate.index)

    return bool(
        (candidate <= baseline + 1e-10).all()
    )


print("===== DEVELOPMENT RECOVERY CONSTRAINTS =====")

gates = []

for _, row in comparison.iterrows():

    name = row["policy"]

    if name == "frozen_v4":

        continue

    reduction = float(
        reference["fallback_rate"] - row["fallback_rate"]
    )

    checks = {
        "fallback_improvement":
            reduction >= 0.005,

        "unsafe_total":
            row["unsafe"] <= reference["unsafe"],

        "unsafe_per_parent":
            grouped_constraint(
                parent, name,
                ["parent_episode_id"], "unsafe"
            ),

        "unsafe_per_fault_domain":
            grouped_constraint(
                fault_domain, name,
                ["dataset", "scenario"], "unsafe"
            ),

        "normal_operation":
            row["normal_rate"] >= reference["normal_rate"],

        "healthy_withholding":
            row["withheld"] <= reference["withheld"],

        "premature_count":
            row["premature"] <= reference["premature"],

        "premature_rate":
            (
                np.isfinite(row["premature_rate"])
                and row["premature_rate"]
                <= reference["premature_rate"]
            ),

        "fallback_broad_domains":
            grouped_constraint(
                broad, name,
                ["domain"], "fallback_rate"
            )
    }

    gates.append({
        "policy": name,
        "fallback_reduction_pp": reduction * 100,
        **{
            key: bool(value)
            for key, value in checks.items()
        },
        "feasible": all(checks.values())
    })

gate_table = pd.DataFrame(gates)

gate_table.to_csv(
    OUT / "recovery_selection_gates.csv",
    index=False
)

ranked = gate_table[
    gate_table["feasible"]
].sort_values(
    "fallback_reduction_pp",
    ascending=False
)

selected_policy = (
    ranked.iloc[0]["policy"]
    if len(ranked)
    else "frozen_v4"
)

best = comparison[
    comparison["policy"] == selected_policy
].iloc[0]

print(
    comparison.round(5).to_string(index=False)
)

print(
    gate_table.round(5).to_string(index=False)
)

selected_configuration = {
    "selected_policy": selected_policy,
    "configuration": candidates[selected_policy],
    "development_gate_passed": bool(len(ranked)),
    "predictor_path": (
        str(v5_path.relative_to(ROOT))
        if len(ranked)
        else str(v4_path.relative_to(ROOT))
    ),
    "calibration_path": (
        str(v5_calibration_path.relative_to(ROOT))
        if len(ranked)
        else str(v4_calibration_path.relative_to(ROOT))
    ),
    "independent_validation_required": True,
    "deployment_approved": False
}

save(
    OUT / "selected_recovery_policy.json",
    selected_configuration
)

print("===== FINAL PROTECTED ARTIFACT VERIFICATION =====")

verify(snapshot)
verify(protected)
verify(frozen)
verify(previous)
verify(mixed_sources)

print("[PASS] Previous artifacts unchanged")

report = {
    "completed_implementation_step": "88F",
    "development_parent_episodes": 16,
    "development_fault_episodes": 224,
    "compared_policies": len(candidates),
    "new_recovery_configurations": len(settings),
    "matched_offline_replays": len(results),
    "verified_prediction_targets": verified_predictions,
    "feasible_candidates": int(len(ranked)),
    "selected_policy": selected_policy,
    "development_gate_passed": bool(len(ranked)),
    "v4_fallback_rate": float(reference["fallback_rate"]),
    "selected_fallback_rate": float(best["fallback_rate"]),
    "fallback_reduction_pp": float(
        100 * (
            reference["fallback_rate"]
            - best["fallback_rate"]
        )
    ),
    "v4_normal_rate": float(reference["normal_rate"]),
    "selected_normal_rate": float(best["normal_rate"]),
    "v4_unsafe_frames": int(reference["unsafe"]),
    "selected_unsafe_frames": int(best["unsafe"]),
    "v4_healthy_withheld": int(reference["withheld"]),
    "selected_healthy_withheld": int(best["withheld"]),
    "v4_premature_restorations": int(reference["premature"]),
    "selected_premature_restorations": int(best["premature"]),
    "observable_fault_quarantine_preserved": True,
    "parent_heldout_calibration_used": True,
    "independent_test_loaded": False,
    "previous_artifacts_unchanged": True,
    "real_world_safety_certified": False,
    "deployment_approved": False,
    "execution_seconds": time.perf_counter() - started,
    "all_implementation_checks_passed": True
}

save(
    OUT / "verification.json",
    report
)

print(json.dumps(report, indent=4))

if len(ranked):

    print("[PASS] Recovery development constraints satisfied")

else:

    print("[INFO] No recovery policy meets every constraint")

    print("[INFO] Original recovery policy retained")

print("=" * 65)
print("STEP 88F COMPLETED SUCCESSFULLY")
print("=" * 65)
