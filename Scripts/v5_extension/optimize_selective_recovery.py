import sys
import json
import time
import hashlib

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.special import expit

ROOT = Path.cwd()

for folder in [

    "Scripts",

    "Scripts/v3",

    "Scripts/v4",

    "Scripts/v5_extension"
]:

    sys.path.insert(
        0, str(ROOT / folder)
    )

from recurrence_memory import observable_faults

from recurrence_hazard_features import (
    encode_features,
    feature_names
)

from recovery_supervisor import RecoverySupervisor

from adaptive_recovery_supervisor import (
    AdaptiveRecoverySupervisor
)

from selective_recovery_supervisor import (
    SelectiveRecoverySupervisor
)

OUT = ROOT / "Results/v5_extension/selective_optimization"

OUT.mkdir(parents=True, exist_ok=True)

EVALUATION = ROOT / "Results/v5/mixed_motion_evaluation"

PREVIOUS = ROOT / "Results/v5_extension/adaptive_optimization"

SENSORS = ["camera", "lidar", "radar"]

SOURCES = {

    "original":
        ROOT /
        "Datasets/processed/research_dataset/dataset_manifest.csv",

    "v2_augmented":
        ROOT /
        "Datasets/processed/v2_augmentation/augmentation_manifest.csv",

    "v4_diverse":
        ROOT /
        "Datasets/processed/v4/diverse_faults/dataset_manifest.csv",

    "v5_mixed_motion":
        ROOT /
        "Datasets/processed/v5/mixed_motion_faults/dataset_manifest.csv"
}


def load(path):

    return json.loads(
        Path(path).read_text()
    )


def save(path, payload):

    Path(path).write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False
        )
    )


def sha(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verify(hashes):

    for name, expected in hashes.items():

        assert sha(ROOT / name) == expected, name


started = time.perf_counter()

print("===== VERIFYING FROZEN PROTOCOL AND IMPLEMENTATION =====")

implementation = (
    ROOT /
    "Results/v5_extension/selective_supervisor"
)

report112 = load(
    implementation / "verification.json"
)

assert report112["completed_implementation_step"] == 112

assert report112["all_implementation_checks_passed"]

assert report112["original_policy_equivalence_verified"]

assert not report112["candidate_parameters_changed"]

refined_hashes = load(
    implementation / "source_hashes.json"
)

previous_hashes = load(
    PREVIOUS / "source_hashes.json"
)

verify(refined_hashes)

verify(previous_hashes)

protocol_path = (
    ROOT /
    "Configs/v5_extension/refined_recovery_protocol.json"
)

protocol = load(protocol_path)

candidates = protocol["candidates"]

assert len(candidates) == 8

assert not protocol["safety_constraints_relaxed"]

assert protocol["maximum_new_optimization_rounds_in_this_amendment"] == 1

anchor_name = protocol["diagnostic_anchor"]

anchor_parameters = protocol[
    "diagnostic_anchor_parameters"
]

criteria = protocol["acceptance_criteria"]

assert criteria["minimum_fallback_reduction_pp"] == 1.0

print("[PASS] Refined candidate configuration verified")

execution = {

    "implementation_step": 113,

    "protocol_sha256":
        sha(protocol_path),

    "compared_policies": 10,

    "planned_development_episodes": 224,

    "planned_matched_replays": 2240,

    "planned_replayed_control_steps": 2688000,

    "primary_baseline": "frozen_v4",

    "diagnostic_anchor": anchor_name,

    "new_candidates": list(candidates),

    "selection_rule":
        protocol["selection_rule"],

    "fresh_development_confirmation_required":
        True,

    "independent_test_allowed": False
}

save(
    OUT / "execution_protocol.json",
    execution
)


print("===== LOADING FROZEN PREDICTORS =====")

selection = load(
    EVALUATION / "selected_candidate.json"
)

assert selection["selected_candidate"] == "v5_combined"

assert selection["development_gate_passed"]

v4_path = ROOT / "Models/v4/selected_predictor.joblib"

v5_path = ROOT / selection["candidate_checkpoint"]

assert sha(v5_path) == selection["candidate_sha256"]

v4 = joblib.load(v4_path)

v5 = joblib.load(v5_path)

for checkpoint in (v4, v5):

    assert checkpoint["variant"] == "target_cross"

    assert list(checkpoint["feature_names"]) == list(
        feature_names("target_cross")
    )

v4_calibration_path = (
    ROOT / "Models/v4/calibration.json"
)

v5_calibration_path = (
    ROOT / selection["calibration_path"]
)

v4_calibration = load(v4_calibration_path)

v5_calibration = load(v5_calibration_path)

assert v5_calibration["model_sha256"] == sha(v5_path)

folds_path = EVALUATION / "parent_folds.json"

parent_folds = load(folds_path)

baseline_configuration_path = (
    ROOT / "Configs/v4/frozen_recovery_policy.json"
)

baseline_parameters = load(
    baseline_configuration_path
)["configuration"]["parameters"]

assert baseline_parameters["dwell_frames"] == 5

assert np.isclose(
    baseline_parameters["risk_threshold"],
    0.20
)

print("[PASS] Both frozen predictors and calibrators verified")


def calibrate(p, config):

    p = np.asarray(p, dtype=float)

    if config["method"] == "identity":

        return p.copy()

    assert config["method"] == "platt"

    p = np.clip(
        p, 1e-6, 1 - 1e-6
    )

    return expit(

        config["coefficient"]

        * np.log(p / (1 - p))

        + config["intercept"]
    )


print("===== LOADING DEVELOPMENT EPISODES ONLY =====")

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
    tables,
    ignore_index=True
)

assert len(manifest) == 224

assert manifest["episode_id"].is_unique

assert manifest["parent_episode_id"].nunique() == 16

matched_path = (
    EVALUATION /
    "matched_validation_predictions.csv.gz"
)

matched = pd.read_csv(

    matched_path,

    usecols=[

        "episode_id",

        "frame",

        "sensor_index",

        "frozen_v4",

        "v5_combined",

        "v4_deployment_calibrated",

        "v5_combined_oof"
    ]
)

assert len(matched) == 359569

assert not matched.duplicated([

    "episode_id",

    "frame",

    "sensor_index"
]).any()

assert set(
    matched["episode_id"]
).issubset(
    set(manifest["episode_id"])
)

matched_groups = {

    name: table

    for name, table in matched.groupby("episode_id")
}

source_paths = list(SOURCES.values()) + [

    v4_path,

    v5_path,

    v4_calibration_path,

    v5_calibration_path,

    folds_path,

    baseline_configuration_path,

    matched_path,

    EVALUATION / "selected_candidate.json",

    PREVIOUS / "matched_adaptive_replays.csv",

    protocol_path,

    ROOT /
    "Scripts/v5_extension/selective_recovery_supervisor.py"
]

input_hashes = {

    str(path.relative_to(ROOT)): sha(path)

    for path in source_paths
}


def checked_path(entry, field):

    path = (
        ROOT / entry[field]
    ).resolve()

    relative = path.relative_to(ROOT)

    assert relative.parts[:2] == (
        "Datasets", "processed"
    )

    assert not any(

        word in component.lower()

        for component in relative.parts

        for word in ("independent", "test")
    )

    digest = sha(path)

    key = field.replace(
        "_path", "_sha256"
    )

    expected = entry.get(key)

    if expected is not None and pd.notna(expected):

        assert digest == expected, path

    input_hashes[str(relative)] = digest

    return path


print("[PASS] 224 development episodes selected")
print("[PASS] Previous independent test arrays excluded")


def replay(

    entry,

    observed,

    active,

    future,

    risk4,

    risk5,

    name
):

    is_baseline = (
        name == "frozen_v4"
    )

    is_anchor = (
        name == anchor_name
    )

    if is_baseline:

        policy = RecoverySupervisor(
            **baseline_parameters
        )

    elif is_anchor:

        policy = AdaptiveRecoverySupervisor(
            **anchor_parameters
        )

    else:

        policy = SelectiveRecoverySupervisor(
            **candidates[name]
        )

    n = len(observed)

    q = np.zeros(
        (n, 3), dtype=bool
    )

    restored = np.zeros_like(q)

    selective = np.zeros_like(q)

    rescue = np.zeros_like(q)

    replay_started = time.perf_counter()


    # Only causal observations and risk scores
    # enter the supervisor.

    for t in range(n):

        if is_baseline:

            decision = policy.step(

                observed[t],

                risk4[t]
            )

        else:

            decision = policy.step(

                observed[t],

                risk4[t],

                risk5[t]
            )

        q[t] = decision["quarantined"]

        restored[t] = decision["restored"]

        if not is_baseline:

            rescue[t] = decision["fallback_restored"]

        if not is_baseline and not is_anchor:

            selective[t] = decision["selective_restored"]


    elapsed = (
        time.perf_counter() - replay_started
    )

    observable_unsafe = int(
        (observed & ~q).sum()
    )

    assert observable_unsafe == 0

    assert not np.any(
        observed & restored
    )

    assert not np.any(
        restored & q
    )

    assert np.all(
        rescue.sum(axis=1) <= 1
    )

    assert np.all(
        selective.sum(axis=1) <= 1
    )

    assert not np.any(
        selective & ~restored
    )

    known4 = (

        np.isfinite(risk4)

        & (risk4 >= 0)

        & (risk4 <= 1)
    )

    known5 = (

        np.isfinite(risk5)

        & (risk5 >= 0)

        & (risk5 <= 1)
    )

    if is_baseline:

        assert not np.any(
            restored & ~known4
        )

    else:

        assert not np.any(
            restored & ~(known4 & known5)
        )


    # Ground truth is used only for evaluation
    # after all recovery decisions.

    unavailable = q.sum(axis=1)

    assert not np.any(

        selective.any(axis=1)

        & (unavailable != 1)
    )

    return {

        "policy": name,

        "episode_id": entry["episode_id"],

        "parent_episode_id":
            entry["parent_episode_id"],

        "dataset": entry["dataset"],

        "domain": entry["domain"],

        "scenario": entry["scenario"],

        "frames": n,

        "unsafe":
            int((active & ~q).sum()),

        "withheld":
            int((~active & q).sum()),

        "observable_faults_trusted":
            observable_unsafe,

        "premature":
            int(
                (
                    restored[:-20]
                    & future[:-20]
                ).sum()
            ),

        "evaluable":
            int(restored[:-20].sum()),

        "normal_frames":
            int((unavailable == 0).sum()),

        "degraded_frames":
            int((unavailable == 1).sum()),

        "fallback_frames":
            int((unavailable >= 2).sum()),

        "rescue_restorations":
            int(rescue.sum()),

        "selective_restorations":
            int(selective.sum()),

        "mean_policy_latency_ms":
            elapsed * 1000 / n
    }


print("===== EXECUTING MATCHED SELECTIVE OPTIMIZATION =====")

rows = []

verified_predictions = 0

names = [

    "frozen_v4",

    anchor_name

] + list(candidates)


for number, entry in enumerate(

    manifest.to_dict("records"),

    start=1
):

    with np.load(

        checked_path(entry, "observation_path"),

        allow_pickle=False
    ) as file:

        x = file["x"]

    with np.load(

        checked_path(entry, "label_path"),

        allow_pickle=False
    ) as file:

        active = file[
            "failure_active"
        ].astype(bool)

        onset = file[
            "failure_onset"
        ].astype(bool)

    n = len(x)

    assert n == 1200

    assert x.shape == (n, 3, 5)

    assert active.shape == onset.shape == (n, 3)

    assert np.isfinite(x).all()

    observed = observable_faults(x)

    future = np.zeros_like(
        onset, dtype=bool
    )

    for lag in range(1, 21):

        future[:-lag] |= onset[lag:]


    t = np.repeat(
        np.arange(59, n), 3
    )

    s = np.tile(
        np.arange(3), n - 59
    )

    features = encode_features(

        x,

        t,

        s,

        "target_cross"
    ).astype(np.float32)

    p4 = v4["model"].predict_proba(
        features
    )[:, 1]

    p5 = v5["model"].predict_proba(
        features
    )[:, 1]

    risk4 = np.full(
        (n, 3), np.nan
    )

    risk5 = np.full(
        (n, 3), np.nan
    )

    raw4 = risk4.copy()

    raw5 = risk5.copy()

    raw4[t, s] = p4

    raw5[t, s] = p5

    risk4[t, s] = calibrate(

        p4,

        v4_calibration
    )

    fold = str(
        parent_folds[entry["parent_episode_id"]]
    )

    for j, sensor in enumerate(SENSORS):

        mask = s == j

        calibration = v5_calibration[
            "folds"
        ][fold][sensor]

        risk5[t[mask], j] = calibrate(

            p5[mask],

            calibration
        )


    if entry["episode_id"] in matched_groups:

        expected = matched_groups[
            entry["episode_id"]
        ]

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


    for name in names:

        rows.append(

            replay(

                entry,

                observed,

                active,

                future,

                risk4,

                risk5,

                name
            )
        )


    if number % 5 == 0 or number == 224:

        pd.DataFrame(rows).to_csv(

            OUT / "optimization_progress.csv",

            index=False
        )

        print(

            "Episodes:",

            number, "/ 224",

            "| Replays:",

            len(rows), "/ 2240",

            "| Seconds:",

            round(
                time.perf_counter() - started,
                1
            ),

            flush=True
        )


assert verified_predictions == 359569

results = pd.DataFrame(rows)

assert len(results) == 2240

assert results["frames"].sum() == 2688000

assert results["observable_faults_trusted"].sum() == 0

assert not results.duplicated([

    "episode_id",

    "policy"
]).any()

assert (

    results.groupby("episode_id")["policy"]
    .nunique() == 10
).all()

results.to_csv(

    OUT / "matched_selective_replays.csv",

    index=False
)


print("===== VERIFYING V4 AND ADAPTIVE ANCHOR REPRODUCTION =====")

previous = pd.read_csv(

    PREVIOUS / "matched_adaptive_replays.csv"
)

metrics = [

    "frames",

    "unsafe",

    "withheld",

    "premature",

    "evaluable",

    "normal_frames",

    "fallback_frames"
]

for name in ("frozen_v4", anchor_name):

    old = previous[
        previous["policy"] == name
    ].set_index("episode_id").sort_index()

    new = results[
        results["policy"] == name
    ].set_index("episode_id").sort_index()

    pd.testing.assert_frame_equal(

        old[metrics],

        new[metrics],

        check_dtype=False
    )

    print("[PASS] Exact reproduction:", name)


print("===== RECONSTRUCTING ALL ACCEPTANCE CONSTRAINTS =====")

numeric = metrics + [

    "degraded_frames",

    "observable_faults_trusted",

    "rescue_restorations",

    "selective_restorations"
]

summary = results.groupby(
    "policy"
)[numeric].sum()

summary["normal_rate"] = (

    summary["normal_frames"]

    / summary["frames"]
)

summary["fallback_rate"] = (

    summary["fallback_frames"]

    / summary["frames"]
)

summary["premature_rate"] = (

    summary["premature"]

    / summary["evaluable"].replace(
        0, np.nan
    )
)

baseline = summary.loc["frozen_v4"]

anchor = summary.loc[anchor_name]

assert int(baseline["fallback_frames"]) == 37043

assert int(baseline["unsafe"]) == 3293

assert int(anchor["fallback_frames"]) == 36178

summary["fallback_reduction_pp"] = (

    baseline["fallback_rate"]

    - summary["fallback_rate"]

) * 100

summary["unsafe_difference"] = (

    summary["unsafe"]

    - baseline["unsafe"]
)

summary["withheld_difference"] = (

    summary["withheld"]

    - baseline["withheld"]
)

summary["premature_difference"] = (

    summary["premature"]

    - baseline["premature"]
)

parent = results.groupby([

    "parent_episode_id",

    "policy"

])["unsafe"].sum().unstack("policy")

domain = results.groupby([

    "dataset",

    "scenario",

    "policy"

])["unsafe"].sum().unstack("policy")

assert not parent.isna().any().any()

assert not domain.isna().any().any()

parent_diff = parent.sub(
    parent["frozen_v4"],
    axis=0
)

domain_diff = domain.sub(
    domain["frozen_v4"],
    axis=0
)

broad = results.groupby([

    "domain",

    "policy"

])[["fallback_frames", "frames"]].sum()

broad_rate = (

    broad["fallback_frames"]

    / broad["frames"]

).unstack("policy")

broad_diff = broad_rate.sub(
    broad_rate["frozen_v4"],
    axis=0
)

gates = pd.DataFrame(
    index=summary.index
)

gates["aggregate_safety"] = (

    summary["unsafe"] <= baseline["unsafe"]
)

gates["parent_safety"] = (

    parent_diff <= 0

).all(axis=0)

gates["fault_domain_safety"] = (

    domain_diff <= 0

).all(axis=0)

gates["healthy_withholding"] = (

    summary["withheld"] <= baseline["withheld"]
)

gates["premature_count"] = (

    summary["premature"] <= baseline["premature"]
)

gates["premature_rate_gate"] = (

    summary["premature_rate"]

    <= baseline["premature_rate"]
)

gates["normal_availability"] = (

    summary["normal_rate"]

    >= baseline["normal_rate"]
)

gates["fallback_improvement"] = (

    summary["fallback_reduction_pp"]

    >= criteria["minimum_fallback_reduction_pp"]
)

gates["broad_domain_availability"] = (

    broad_diff <= 0

).all(axis=0)

gates["observable_fault_quarantine"] = (

    summary["observable_faults_trusted"] == 0
)

gate_names = list(gates.columns)

assert len(gate_names) == 10

gates["failed_constraints"] = (

    ~gates[gate_names]

).sum(axis=1)

gates["failed_constraint_names"] = [

    ";".join(

        name

        for name in gate_names

        if not bool(row[name])
    )

    for _, row in gates.iterrows()
]

gates["feasible"] = (

    gates["failed_constraints"] == 0
)

comparison = summary.join(gates)

comparison["parent_regressions"] = (

    parent_diff > 0

).sum(axis=0)

comparison["fault_domain_regressions"] = (

    domain_diff > 0

).sum(axis=0)

comparison.to_csv(
    OUT / "selective_policy_comparison.csv"
)

gates.to_csv(
    OUT / "candidate_acceptance_gates.csv"
)

parent_diff.to_csv(
    OUT / "parent_unsafe_differences.csv"
)

domain_diff.to_csv(
    OUT / "fault_domain_unsafe_differences.csv"
)

broad_diff.to_csv(
    OUT / "broad_domain_fallback_differences.csv"
)


print("===== FINAL CANDIDATE RANKING =====")

new_candidates = comparison.loc[
    list(candidates)
].copy()

ranked = new_candidates.reset_index().sort_values(

    [

        "failed_constraints",

        "fallback_reduction_pp",

        "unsafe",

        "premature",

        "withheld",

        "policy"
    ],

    ascending=[

        True,

        False,

        True,

        True,

        True,

        True
    ]
)

ranked.to_csv(

    OUT / "candidate_diagnostic_ranking.csv",

    index=False
)

feasible = ranked[
    ranked["feasible"]
].copy()

feasible.to_csv(

    OUT / "feasible_candidate_ranking.csv",

    index=False
)

print(

    ranked[[

        "policy",

        "fallback_reduction_pp",

        "unsafe_difference",

        "selective_restorations",

        "parent_regressions",

        "fault_domain_regressions",

        "failed_constraints",

        "failed_constraint_names"

    ]].round(5).to_string(index=False)
)


print("===== FREEZING DEVELOPMENT SELECTION =====")

if len(feasible):

    best = feasible.iloc[0]

    selected_name = str(
        best["policy"]
    )

    selected_parameters = candidates[
        selected_name
    ]

    gate_passed = True

else:

    selected_name = "frozen_v4"

    selected_parameters = baseline_parameters

    gate_passed = False

decision = {

    "implementation_step": 113,

    "selected_policy": selected_name,

    "selected_parameters":
        selected_parameters,

    "development_gate_passed":
        gate_passed,

    "feasible_candidates":
        len(feasible),

    "configuration_frozen_before_fresh_collection":
        True,

    "fresh_development_confirmation_required":
        True,

    "fresh_development_collection_authorized":
        gate_passed,

    "fresh_development_confirmation_completed":
        False,

    "v4_model_sha256":
        sha(v4_path),

    "v5_model_sha256":
        sha(v5_path),

    "v4_calibration_sha256":
        sha(v4_calibration_path),

    "v5_calibration_sha256":
        sha(v5_calibration_path),

    "selective_supervisor_sha256":
        sha(
            ROOT /
            "Scripts/v5_extension/selective_recovery_supervisor.py"
        ),

    "protocol_sha256":
        sha(protocol_path),

    "live_experiment_approved":
        False,

    "recovery_availability_resolved":
        False,

    "candidate_retuning_on_fresh_confirmation":
        False,

    "deployment_approved":
        False
}

save(
    OUT / "selection_decision.json",
    decision
)

save(

    ROOT /
    "Configs/v5_extension/selective_selection_decision.json",

    decision
)


print("===== VERIFYING PREVIOUS RESEARCH INTEGRITY =====")

verify(input_hashes)

verify(refined_hashes)

verify(previous_hashes)

save(

    OUT / "source_hashes.json",

    input_hashes | refined_hashes | previous_hashes
)

closest = ranked.iloc[0]

report = {

    "completed_implementation_step": 113,

    "development_parent_episodes": 16,

    "development_fault_episodes": 224,

    "new_selective_candidates": 8,

    "compared_policies": 10,

    "matched_replays": len(results),

    "replayed_control_steps":
        int(results["frames"].sum()),

    "verified_prediction_targets":
        verified_predictions,

    "exact_v4_reproduction": True,

    "exact_adaptive_anchor_reproduction": True,

    "observable_faults_trusted": 0,

    "feasible_candidates": len(feasible),

    "selected_policy": selected_name,

    "development_gate_passed":
        gate_passed,

    "closest_candidate_diagnostic_only":
        str(closest["policy"]),

    "closest_candidate_fallback_reduction_pp":
        float(closest["fallback_reduction_pp"]),

    "closest_candidate_failed_constraints":
        int(closest["failed_constraints"]),

    "closest_candidate_rejection_reasons":
        str(closest["failed_constraint_names"]),

    "closest_candidate_selective_restorations":
        int(closest["selective_restorations"]),

    "selected_fallback_reduction_pp":

        float(
            feasible.iloc[0]["fallback_reduction_pp"]
        )

        if gate_passed else 0.0,

    "fresh_development_collection_authorized":
        gate_passed,

    "fresh_development_confirmation_completed":
        False,

    "recovery_availability_resolved": False,

    "independent_live_v5_experiment_approved":
        False,

    "candidate_parameters_changed": False,

    "acceptance_constraints_relaxed": False,

    "independent_test_observations_loaded": False,

    "models_retrained": False,

    "previous_artifacts_unchanged": True,

    "execution_seconds":
        round(time.perf_counter() - started, 3),

    "all_implementation_checks_passed": True
}

save(
    OUT / "verification.json",
    report
)

print(json.dumps(report, indent=2))

if gate_passed:

    print(
        "[PASS] Development-qualified selective policy frozen"
    )

    print(
        "[INFO] Fresh development confirmation authorized"
    )

else:

    print(
        "[INFO] No refined candidate passes all constraints"
    )

    print(
        "[INFO] Frozen V4 retained; fresh candidate collection blocked"
    )

print("=" * 65)

print("STEP 113 SELECTIVE RECOVERY OPTIMIZATION COMPLETED")

print("=" * 65)

