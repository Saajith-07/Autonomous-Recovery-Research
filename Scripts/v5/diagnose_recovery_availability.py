import sys
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path.cwd()

for directory in ["Scripts", "Scripts/v3", "Scripts/v4"]:
    sys.path.insert(0, str(ROOT / directory))

from recurrence_memory import observable_faults

from recurrence_hazard_features import encode_features

from risk_calibration import apply_calibration

from recovery_supervisor import RecoverySupervisor

OUT = ROOT / "Results/v5/availability_diagnostics"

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
print("V4 DEVELOPMENT RECOVERY ROOT-CAUSE ANALYSIS")
print("=" * 65)

print("\n===== FROZEN IMPLEMENTATION VERIFICATION =====")

live = json.loads(
    (
        ROOT /
        "Results/v5/v4_vehicle_trials/live_artifacts.json"
    ).read_text()
)

for path, expected in live.items():
    assert digest(ROOT / path) == expected, path

model_path = ROOT / "Models/v4/selected_predictor.joblib"

calibration_path = ROOT / "Models/v4/calibration.json"

policy_path = ROOT / "Configs/v4/frozen_recovery_policy.json"

frozen = json.loads(policy_path.read_text())

assert digest(model_path) == frozen["predictor_sha256"]

assert digest(calibration_path) == frozen["calibrator_sha256"]

configuration = frozen["configuration"]

assert configuration["type"] == "fixed"

parameters = configuration["parameters"]

threshold = parameters["risk_threshold"]
dwell = parameters["dwell_frames"]

assert threshold == 0.2
assert dwell == 5

checkpoint = joblib.load(model_path)

assert checkpoint["variant"] == "target_cross"

model = checkpoint["model"]

calibration = json.loads(
    calibration_path.read_text()
)

protected = {}

def protect(path):

    path = Path(path)

    protected[str(path.relative_to(ROOT))] = digest(path)


for path in [
    model_path,
    calibration_path,
    policy_path,
    ROOT / "Scripts/recovery_supervisor.py",
    ROOT / "Scripts/recurrence_memory.py",
    ROOT / "Scripts/v4/recurrence_hazard_features.py",
    ROOT / "Scripts/v3/risk_calibration.py",
    ROOT / "Results/v4/recovery/policy_comparison.csv",
    ROOT / "Results/v5/live_statistics/verification.json"
]:
    protect(path)

print("[PASS] V4 frozen model and policy verified")

print("\n===== LOADING DEVELOPMENT MANIFESTS =====")

sources = {
    "original":
        "Datasets/processed/research_dataset/dataset_manifest.csv",

    "augmented":
        "Datasets/processed/v2_augmentation/augmentation_manifest.csv",

    "diverse":
        "Datasets/processed/v4/diverse_faults/dataset_manifest.csv"
}

tables = []

for domain, source in sources.items():

    path = ROOT / source

    protect(path)

    manifest = pd.read_csv(path)

    manifest = manifest[
        manifest["split"] == "validation"
    ].copy()

    manifest["development_domain"] = domain

    tables.append(manifest)

manifest = pd.concat(
    tables, ignore_index=True
)

assert manifest.split.eq("validation").all()

assert manifest.episode_id.is_unique

assert manifest.parent_episode_id.nunique() == 8

print(
    manifest.groupby([
        "development_domain", "scenario"
    ]).size().to_string()
)

print("[PASS] Validation episodes only")
print("[PASS] Eight independent development parents")

rows = []
risk_values = []


def longest_run(values):

    best = 0
    current = 0

    for value in values:

        current = current + 1 if value else 0

        best = max(best, current)

    return best


def replay(entry, observed, active, onset, risk, name):

    risk_threshold = (
        None if name == "dwell_only_diagnostic"
        else threshold
    )

    supervisor = RecoverySupervisor(
        dwell_frames=dwell,
        risk_threshold=risk_threshold
    )

    n = len(observed)

    counters = {
        "frames": n,
        "normal_frames": 0,
        "degraded_frames": 0,
        "fallback_frames": 0,
        "unsafe": 0,
        "observable_fault_trusted": 0,
        "truth_healthy_withheld": 0,
        "observable_healthy_withheld": 0,
        "blocked_dwell": 0,
        "blocked_unknown_risk": 0,
        "blocked_high_risk": 0,
        "blocked_high_risk_truth_healthy": 0,
        "eligible_risk_checks": 0,
        "eligible_risk_above_threshold": 0,
        "fallback_with_at_least_two_observed_faults": 0,
        "fallback_with_fewer_than_two_observed_faults": 0,
        "fallback_risk_gate_decisive": 0,
        "evaluable_restorations": 0,
        "premature_restorations": 0
    }

    fallback_sequence = []

    for t in range(n):

        previous = supervisor.quarantined.copy()

        decision = supervisor.step(
            observed[t], risk[t]
        )

        q = decision["quarantined"]

        restored = decision["restored"]

        healthy = ~observed[t]

        counters[
            decision["mode"] + "_frames"
        ] += 1

        trusted_faults = observed[t] & ~q

        assert not trusted_faults.any()

        counters["observable_fault_trusted"] += int(
            trusted_faults.sum()
        )

        counters["unsafe"] += int(
            (active[t] & ~q).sum()
        )

        counters["truth_healthy_withheld"] += int(
            (~active[t] & q).sum()
        )

        counters["observable_healthy_withheld"] += int(
            (healthy & q).sum()
        )

        eligible = (
            previous
            & healthy
            & (supervisor.healthy_streak >= dwell)
        )

        valid = (
            np.isfinite(risk[t])
            & (risk[t] >= 0)
            & (risk[t] <= 1)
        )

        above = valid & (risk[t] > threshold)

        counters["eligible_risk_checks"] += int(
            (eligible & valid).sum()
        )

        counters["eligible_risk_above_threshold"] += int(
            (eligible & above).sum()
        )

        if name == "frozen_v4":

            risk_values.extend(
                risk[t][eligible & valid].tolist()
            )

        blocked_dwell = (
            q & healthy & ~eligible
        )

        blocked_unknown = np.zeros(3, dtype=bool)
        blocked_high = np.zeros(3, dtype=bool)

        if risk_threshold is not None:

            blocked_unknown = (
                q & eligible & ~valid
            )

            blocked_high = (
                q & eligible & above
            )

        assert np.array_equal(
            q & healthy,
            blocked_dwell | blocked_unknown | blocked_high
        )

        counters["blocked_dwell"] += int(
            blocked_dwell.sum()
        )

        counters["blocked_unknown_risk"] += int(
            blocked_unknown.sum()
        )

        counters["blocked_high_risk"] += int(
            blocked_high.sum()
        )

        counters[
            "blocked_high_risk_truth_healthy"
        ] += int(
            (blocked_high & ~active[t]).sum()
        )

        fallback = decision["mode"] == "fallback"

        fallback_sequence.append(fallback)

        if fallback:

            if observed[t].sum() >= 2:

                counters[
                    "fallback_with_at_least_two_observed_faults"
                ] += 1

            else:

                counters[
                    "fallback_with_fewer_than_two_observed_faults"
                ] += 1

            # Counterfactual attribution at this frame.
            # No change is made to the actual supervisor.

            if int(q.sum() - blocked_high.sum()) < 2:

                counters[
                    "fallback_risk_gate_decisive"
                ] += 1

        if t + 20 < n:

            recurrence = onset[
                t + 1:t + 21
            ].any(axis=0)

            counters[
                "evaluable_restorations"
            ] += int(restored.sum())

            counters[
                "premature_restorations"
            ] += int(
                (restored & recurrence).sum()
            )

    counters["longest_fallback_run"] = longest_run(
        fallback_sequence
    )

    counters["ending_quarantined_sensors"] = int(
        supervisor.quarantined.sum()
    )

    counters["ending_fallback"] = int(
        fallback_sequence[-1]
    )

    return {
        "episode_id": entry["episode_id"],
        "parent_episode_id": entry["parent_episode_id"],
        "development_domain": entry["development_domain"],
        "fault_family": entry["scenario"],
        "policy": name,
        **counters
    }


print("\n===== MATCHED DEVELOPMENT REPLAY =====")

for number, entry in enumerate(
    manifest.to_dict("records"), 1
):

    observation_path = ROOT / entry["observation_path"]

    label_path = ROOT / entry["label_path"]

    protect(observation_path)
    protect(label_path)

    with np.load(
        observation_path, allow_pickle=False
    ) as file:

        x = file["x"]

    with np.load(
        label_path, allow_pickle=False
    ) as file:

        active = file["failure_active"].astype(bool)

        onset = file["failure_onset"].astype(bool)

    n = len(x)

    assert n >= 60

    assert x.shape == (n, 3, 5)
    assert active.shape == (n, 3)
    assert onset.shape == (n, 3)

    observed = observable_faults(x)

    times = np.repeat(np.arange(59, n), 3)

    sensors = np.tile(np.arange(3), n - 59)

    features = encode_features(
        x, times, sensors, checkpoint["variant"]
    )

    raw = model.predict_proba(features)[:, 1]

    calibrated = apply_calibration(
        raw, calibration
    )

    raw_risk = np.full((n, 3), np.nan)

    calibrated_risk = np.full((n, 3), np.nan)

    raw_risk[59:] = raw.reshape(-1, 3)

    calibrated_risk[59:] = calibrated.reshape(-1, 3)

    configurations = {
        "frozen_v4": calibrated_risk,
        "v4_raw_risk": raw_risk,
        "dwell_only_diagnostic": calibrated_risk
    }

    for name, risks in configurations.items():

        rows.append(
            replay(
                entry,
                observed,
                active,
                onset,
                risks,
                name
            )
        )

    if number % 10 == 0 or number == len(manifest):

        print(
            "Processed:", number, "/", len(manifest),
            flush=True
        )

results = pd.DataFrame(rows)

assert len(results) == 3 * len(manifest)

assert results.observable_fault_trusted.sum() == 0

results.to_csv(
    OUT / "episode_diagnostics.csv",
    index=False
)


def aggregate(groups):

    excluded = [
        "episode_id",
        "parent_episode_id",
        "development_domain",
        "fault_family",
        "policy",
        "longest_fallback_run"
    ]

    numeric = [
        column for column in results.columns
        if column not in excluded
    ]

    table = results.groupby(groups)[numeric].sum()

    table["normal_rate"] = (
        table.normal_frames / table.frames
    )

    table["fallback_rate"] = (
        table.fallback_frames / table.frames
    )

    table["premature_rate"] = (
        table.premature_restorations
        / table.evaluable_restorations.replace(0, np.nan)
    )

    table["high_risk_block_fraction"] = (
        table.blocked_high_risk
        / table.observable_healthy_withheld.replace(0, np.nan)
    )

    table["risk_decisive_fallback_fraction"] = (
        table.fallback_risk_gate_decisive
        / table.fallback_frames.replace(0, np.nan)
    )

    table["risk_threshold_exceedance_rate"] = (
        table.eligible_risk_above_threshold
        / table.eligible_risk_checks.replace(0, np.nan)
    )

    table["mean_longest_fallback_run"] = (
        results.groupby(groups)
        .longest_fallback_run.mean()
    )

    table["maximum_fallback_run"] = (
        results.groupby(groups)
        .longest_fallback_run.max()
    )

    return table.reset_index()


summary = aggregate(["policy"])

summary.to_csv(
    OUT / "diagnostic_policy_comparison.csv",
    index=False
)

families = aggregate([
    "development_domain", "fault_family", "policy"
])

families.to_csv(
    OUT / "fault_family_diagnostics.csv",
    index=False
)

columns = [
    "policy",
    "normal_rate",
    "fallback_rate",
    "unsafe",
    "truth_healthy_withheld",
    "premature_rate",
    "blocked_dwell",
    "blocked_unknown_risk",
    "blocked_high_risk",
    "risk_decisive_fallback_fraction"
]

print("\n===== DIAGNOSTIC POLICY COMPARISON =====")

print(
    summary[columns]
    .round(4)
    .to_string(index=False)
)

print("\n===== FROZEN V4 FAULT FAMILY DIAGNOSIS =====")

print(
    families[
        families.policy == "frozen_v4"
    ][[
        "development_domain",
        "fault_family",
        "normal_rate",
        "fallback_rate",
        "high_risk_block_fraction",
        "risk_decisive_fallback_fraction"
    ]].round(4).to_string(index=False)
)

print("\n===== ELIGIBLE RESTORATION RISK PROFILE =====")

risk_values = np.asarray(risk_values, dtype=float)

profile = {
    "risk_threshold": threshold,
    "eligible_finite_checks": int(len(risk_values))
}

if len(risk_values):

    profile.update({
        "mean": float(risk_values.mean()),
        "median": float(np.median(risk_values)),
        "p25": float(np.quantile(risk_values, 0.25)),
        "p75": float(np.quantile(risk_values, 0.75)),
        "p95": float(np.quantile(risk_values, 0.95)),
        "above_threshold_fraction":
            float((risk_values > threshold).mean())
    })

(OUT / "restoration_risk_profile.json").write_text(
    json.dumps(profile, indent=4)
)

print(json.dumps(profile, indent=4))

print("\n===== PREVIOUS DEVELOPMENT POLICY EVIDENCE =====")

print(
    pd.read_csv(
        ROOT / "Results/v4/recovery/policy_comparison.csv"
    ).round(4).to_string(index=False)
)

print("\n===== PROTECTED ARTIFACT VERIFICATION =====")

for path, expected in protected.items():
    assert digest(ROOT / path) == expected, path

for path, expected in live.items():
    assert digest(ROOT / path) == expected, path

(OUT / "source_hashes.json").write_text(
    json.dumps(protected, indent=4)
)

print("[PASS] Development inputs unchanged")
print("[PASS] Frozen models and live implementation unchanged")

current = summary[
    summary.policy == "frozen_v4"
].iloc[0]

ablation = summary[
    summary.policy == "dwell_only_diagnostic"
].iloc[0]

report = {
    "completed_implementation_step": 85,
    "development_parent_episodes": 8,
    "development_fault_episodes": len(manifest),
    "diagnostic_configurations": 3,
    "matched_offline_replays": len(results),
    "original_risk_threshold": threshold,
    "original_dwell_frames": dwell,
    "frozen_v4_fallback_rate":
        float(current.fallback_rate),
    "dwell_only_fallback_rate":
        float(ablation.fallback_rate),
    "frozen_v4_high_risk_blocked_sensor_frames":
        int(current.blocked_high_risk),
    "frozen_v4_dwell_blocked_sensor_frames":
        int(current.blocked_dwell),
    "frozen_v4_unknown_risk_blocked_sensor_frames":
        int(current.blocked_unknown_risk),
    "frozen_v4_risk_gate_decisive_fallback_frames":
        int(current.fallback_risk_gate_decisive),
    "frozen_v4_unsafe_frames":
        int(current.unsafe),
    "dwell_only_unsafe_frames":
        int(ablation.unsafe),
    "observable_fault_quarantine_preserved": True,
    "calibration_scope":
        "Frozen deployment calibrator, diagnostic validation replay",
    "diagnostic_ablation_deployment_approved": False,
    "independent_test_observations_loaded": False,
    "model_retrained": False,
    "new_policy_selected": False,
    "original_artifacts_unchanged": True,
    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=4)
)

print(json.dumps(report, indent=4))

print("=" * 65)
print("STEP 85 COMPLETED SUCCESSFULLY")
print("=" * 65)
