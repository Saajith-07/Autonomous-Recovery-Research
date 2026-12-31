import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

ROOT = Path.cwd()

for folder in [
    "Scripts", "Scripts/v3", "Scripts/v4", "Scripts/v5"
]:
    sys.path.insert(0, str(ROOT / folder))

from recurrence_memory import observable_faults

from recurrence_hazard_features import encode_features

from risk_calibration import apply_calibration

from recovery_supervisor import RecoverySupervisor

from availability_supervisor import AvailabilitySupervisor

OUT = ROOT / "Results/v5/recovery_optimization"

OUT.mkdir(parents=True, exist_ok=True)


def digest(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


print("=" * 65)
print("V5 CONSTRAINED RECOVERY AVAILABILITY OPTIMIZATION")
print("=" * 65)

print("\n===== PROTECTED ARTIFACT VERIFICATION =====")

protected = json.loads(
    (
        ROOT /
        "Results/v5/availability_diagnostics/source_hashes.json"
    ).read_text()
)

protected.update(
    json.loads(
        (
            ROOT /
            "Results/v5/v4_vehicle_trials/live_artifacts.json"
        ).read_text()
    )
)

for path, expected in protected.items():
    assert digest(ROOT / path) == expected, path

print("[PASS] Previous development and live artifacts unchanged")

print("\n===== SUPERVISOR UNIT TESTS =====")

supervisor = AvailabilitySupervisor(
    dwell_frames=5,
    fallback_dwell_frames=15,
    fallback_threshold=0.30
)

decision = supervisor.step(
    [True, True, False],
    [0.01, 0.01, 0.01]
)

assert decision["mode"] == "fallback"

assert decision["quarantined"][:2].all()

print("[PASS] Active fault override")

for _ in range(14):

    decision = supervisor.step(
        [False, False, False],
        [0.25, 0.25, 0.10]
    )

    assert decision["mode"] == "fallback"
    assert not decision["restored"].any()

decision = supervisor.step(
    [False, False, False],
    [0.25, 0.25, 0.10]
)

assert decision["fallback_restored"].sum() == 1
assert decision["mode"] == "degraded"

print("[PASS] Extended dwell and single-sensor fallback exit")

decision = supervisor.step(
    [True, True, False],
    [0.01, 0.01, 0.01]
)

assert decision["mode"] == "fallback"

print("[PASS] Immediate re-quarantine")

for _ in range(40):

    decision = supervisor.step(
        [False, False, False],
        [np.nan, np.inf, 0.10]
    )

    assert not decision["restored"].any()

print("[PASS] Invalid and unknown risk blocked")


print("\n===== DEFINING DEVELOPMENT CANDIDATES =====")

candidates = {}

for dwell, confirmation in [
    (5, 1),
    (8, 3),
    (10, 3)
]:

    for fallback_dwell, threshold in [
        (15, 0.25),
        (20, 0.30),
        (30, 0.35),
        (40, 0.35)
    ]:

        name = (
            f"v5_d{dwell}_c{confirmation}"
            f"_fd{fallback_dwell}_r{threshold:.2f}"
        )

        candidates[name] = {
            "dwell_frames": dwell,
            "risk_threshold": 0.20,
            "confirmation_frames": confirmation,
            "fallback_dwell_frames": fallback_dwell,
            "fallback_threshold": threshold,
            "fallback_confirmation_frames": 3
        }

protocol = {
    "selection_data": "development_validation_only",
    "reference_policy": "frozen_v4",
    "candidate_count": len(candidates),
    "candidates": candidates,
    "minimum_fallback_improvement": 0.005,
    "unsafe_count_must_not_increase": True,
    "unsafe_per_parent_must_not_increase": True,
    "unsafe_per_domain_must_not_increase": True,
    "premature_count_must_not_increase": True,
    "premature_rate_must_not_increase": True,
    "normal_rate_must_not_decrease": True,
    "healthy_withholding_must_not_increase": True,
    "ranking": [
        "minimum_fallback_rate",
        "minimum_unsafe_frames",
        "maximum_normal_rate"
    ],
    "independent_test_used": False,
    "deployment_approved": False
}

protocol_path = OUT / "optimization_protocol.json"

if protocol_path.exists():

    assert json.loads(
        protocol_path.read_text()
    ) == protocol

else:

    protocol_path.write_text(
        json.dumps(protocol, indent=4)
    )

print("V5 policy candidates:", len(candidates))

model_path = ROOT / "Models/v4/selected_predictor.joblib"

checkpoint = joblib.load(model_path)

assert checkpoint["variant"] == "target_cross"

calibration = json.loads(
    (
        ROOT / "Models/v4/calibration.json"
    ).read_text()
)

sources = {
    "original":
        "Datasets/processed/research_dataset/dataset_manifest.csv",

    "augmented":
        "Datasets/processed/v2_augmentation/augmentation_manifest.csv",

    "diverse":
        "Datasets/processed/v4/diverse_faults/dataset_manifest.csv"
}

tables = []

for domain, path in sources.items():

    table = pd.read_csv(ROOT / path)

    table = table[
        table.split == "validation"
    ].copy()

    table["domain"] = domain

    tables.append(table)

manifest = pd.concat(tables, ignore_index=True)

assert len(manifest) == 144
assert manifest.episode_id.is_unique
assert manifest.parent_episode_id.nunique() == 8
assert manifest.split.eq("validation").all()


def replay(entry, observed, active, onset, risks, name):

    if name == "frozen_v4":

        supervisor = RecoverySupervisor(
            dwell_frames=5,
            risk_threshold=0.20
        )

    else:

        supervisor = AvailabilitySupervisor(
            **candidates[name]
        )

    n = len(observed)

    unsafe = 0
    withheld = 0
    premature = 0
    evaluable = 0

    normal = 0
    fallback = 0
    fallback_restorations = 0

    for t in range(n):

        decision = supervisor.step(
            observed[t], risks[t]
        )

        q = decision["quarantined"]

        restored = decision["restored"]

        assert not np.any(
            observed[t] & ~q
        )

        unsafe += int((active[t] & ~q).sum())

        withheld += int((~active[t] & q).sum())

        normal += int(decision["mode"] == "normal")

        fallback += int(decision["mode"] == "fallback")

        if "fallback_restored" in decision:

            fallback_restorations += int(
                decision["fallback_restored"].sum()
            )

        if t + 20 < n:

            evaluable += int(restored.sum())

            recurrence = onset[
                t + 1:t + 21
            ].any(axis=0)

            premature += int(
                (restored & recurrence).sum()
            )

    return {
        "episode_id": entry["episode_id"],
        "parent_episode_id": entry["parent_episode_id"],
        "domain": entry["domain"],
        "fault_family": entry["scenario"],
        "policy": name,
        "frames": n,
        "unsafe": unsafe,
        "withheld": withheld,
        "premature": premature,
        "evaluable": evaluable,
        "normal_frames": normal,
        "fallback_frames": fallback,
        "fallback_restorations": fallback_restorations
    }


print("\n===== MATCHED OFFLINE DEVELOPMENT OPTIMIZATION =====")

rows = []

policies = ["frozen_v4"] + list(candidates)

for number, entry in enumerate(
    manifest.to_dict("records"), 1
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

        active = file["failure_active"].astype(bool)

        onset = file["failure_onset"].astype(bool)

    n = len(x)

    observed = observable_faults(x)

    t = np.repeat(np.arange(59, n), 3)

    sensors = np.tile(np.arange(3), n - 59)

    features = encode_features(
        x, t, sensors, checkpoint["variant"]
    )

    p = checkpoint["model"].predict_proba(features)[:, 1]

    p = apply_calibration(p, calibration)

    risks = np.full((n, 3), np.nan)

    risks[59:] = p.reshape(-1, 3)

    for name in policies:

        row = replay(
            entry, observed, active, onset, risks, name
        )

        rows.append(row)

    if number % 10 == 0 or number == len(manifest):

        print(
            "Prepared:", number, "/", len(manifest),
            flush=True
        )

results = pd.DataFrame(rows)

assert len(results) == len(manifest) * len(policies)

results.to_csv(
    OUT / "episode_policy_results.csv",
    index=False
)

summary = results.groupby("policy")[[
    "frames",
    "unsafe",
    "withheld",
    "premature",
    "evaluable",
    "normal_frames",
    "fallback_frames",
    "fallback_restorations"
]].sum()

summary["normal_rate"] = (
    summary.normal_frames / summary.frames
)

summary["fallback_rate"] = (
    summary.fallback_frames / summary.frames
)

summary["premature_rate"] = (
    summary.premature
    / summary.evaluable.replace(0, np.nan)
)

reference = summary.loc["frozen_v4"]

previous = pd.read_csv(
    ROOT /
    "Results/v5/availability_diagnostics/"
    "diagnostic_policy_comparison.csv"
)

previous = previous[
    previous.policy == "frozen_v4"
].iloc[0]

assert int(reference.unsafe) == int(previous.unsafe)

assert int(reference.withheld) == int(
    previous.truth_healthy_withheld
)

assert int(reference.fallback_frames) == int(
    previous.fallback_frames
)

assert int(reference.normal_frames) == int(
    previous.normal_frames
)

assert int(reference.premature) == int(
    previous.premature_restorations
)

assert int(reference.evaluable) == int(
    previous.evaluable_restorations
)

print("[PASS] Step 85 frozen reference reproduced")

parent = results.groupby([
    "parent_episode_id", "policy"
]).unsafe.sum().unstack()

domain = results.groupby([
    "domain", "policy"
]).unsafe.sum().unstack()

parent.to_csv(OUT / "parent_unsafe_comparison.csv")

domain.to_csv(OUT / "domain_unsafe_comparison.csv")

summary["parent_safety_gate"] = [
    bool((parent[name] <= parent["frozen_v4"]).all())
    for name in summary.index
]

summary["domain_safety_gate"] = [
    bool((domain[name] <= domain["frozen_v4"]).all())
    for name in summary.index
]

summary["fallback_improvement_pp"] = (
    reference.fallback_rate - summary.fallback_rate
) * 100

summary["feasible"] = (
    (summary.index != "frozen_v4")
    & (summary.unsafe <= reference.unsafe)
    & summary.parent_safety_gate
    & summary.domain_safety_gate
    & (summary.withheld <= reference.withheld)
    & (summary.premature <= reference.premature)
    & (summary.premature_rate <= reference.premature_rate)
    & (summary.normal_rate >= reference.normal_rate)
    & (
        summary.fallback_rate
        <= reference.fallback_rate - 0.005
    )
)

summary = summary.sort_values(
    ["fallback_rate", "unsafe", "normal_rate"],
    ascending=[True, True, False]
)

summary.to_csv(OUT / "policy_comparison.csv")

print("\n===== DEVELOPMENT CONSTRAINT RESULTS =====")

print(summary[[
    "normal_rate",
    "fallback_rate",
    "unsafe",
    "withheld",
    "premature",
    "premature_rate",
    "parent_safety_gate",
    "domain_safety_gate",
    "feasible"
]].round(5).to_string())

feasible = summary[summary.feasible]

selected = (
    str(feasible.index[0])
    if len(feasible)
    else "frozen_v4"
)

selected_parameters = (
    candidates[selected]
    if selected in candidates
    else {
        "dwell_frames": 5,
        "risk_threshold": 0.20
    }
)

candidate_record = {
    "selected_candidate": selected,
    "parameters": selected_parameters,
    "development_gate_passed": bool(len(feasible)),
    "supervisor": (
        "AvailabilitySupervisor"
        if len(feasible)
        else "RecoverySupervisor"
    ),
    "predictor": "v4_target_cross",
    "candidate_only": True,
    "independent_validation_required": True,
    "deployment_approved": False
}

(OUT / "selected_candidate.json").write_text(
    json.dumps(candidate_record, indent=4)
)

chosen = summary.loc[selected]

for path, expected in protected.items():
    assert digest(ROOT / path) == expected, path

report = {
    "completed_implementation_step": 86,
    "development_parent_episodes": 8,
    "development_fault_episodes": len(manifest),
    "candidate_configurations": len(candidates),
    "matched_replays": len(results),
    "feasible_candidates": len(feasible),
    "selected_candidate": selected,
    "development_gate_passed": bool(len(feasible)),
    "reference_fallback_rate":
        float(reference.fallback_rate),
    "selected_fallback_rate":
        float(chosen.fallback_rate),
    "fallback_improvement_percentage_points":
        float(chosen.fallback_improvement_pp),
    "reference_normal_rate":
        float(reference.normal_rate),
    "selected_normal_rate":
        float(chosen.normal_rate),
    "reference_unsafe_frames":
        int(reference.unsafe),
    "selected_unsafe_frames":
        int(chosen.unsafe),
    "independent_test_loaded": False,
    "model_weights_modified": False,
    "previous_artifacts_unchanged": True,
    "real_world_safety_certified": False,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print("\n===== FINAL DEVELOPMENT VERIFICATION =====")

print(json.dumps(report, indent=4))

if len(feasible):

    print("[PASS] Feasible V5 development candidate found")

else:

    print(
        "[INFO] No candidate meets every constraint. "
        "Original V4 policy retained."
    )

print("=" * 65)
print("STEP 86 COMPLETED SUCCESSFULLY")
print("=" * 65)
