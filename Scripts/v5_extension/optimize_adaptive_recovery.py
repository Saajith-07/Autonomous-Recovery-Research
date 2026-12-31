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

OUT = ROOT / "Results/v5_extension/adaptive_optimization"

OUT.mkdir(parents=True, exist_ok=True)

EVALUATION = (
    ROOT /
    "Results/v5/mixed_motion_evaluation"
)

PREVIOUS = (
    ROOT /
    "Results/v5/mixed_motion_recovery"
)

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


def verify(inventory):

    for name, expected in inventory.items():

        assert sha(ROOT / name) == expected, name


started = time.perf_counter()

print("===== VERIFYING FROZEN CANDIDATES =====")

implementation = (
    ROOT /
    "Results/v5_extension/adaptive_supervisor"
)

verification = load(
    implementation / "verification.json"
)

assert verification["completed_implementation_step"] == 108

assert verification["all_implementation_checks_passed"]

assert verification["candidate_configurations_frozen"] == 26

implementation_hashes = load(

    implementation / "source_hashes.json"
)

verify(implementation_hashes)

protocol_path = (
    ROOT /
    "Configs/v5_extension/adaptive_recovery_protocol.json"
)

protocol = load(protocol_path)

candidates = protocol["candidates"]

assert len(candidates) == 26

assert protocol["minimum_fallback_reduction_pp"] == 1.0

assert not protocol["safety_constraints_relaxed"]

assert not protocol["independent_test_observations_allowed"]

assert protocol["parameters_frozen_before_new_replay"]

print("[PASS] All 26 frozen candidates unchanged")

print("===== FREEZING OPTIMIZATION EXECUTION =====")

execution_protocol = {

    "implementation_step": 109,

    "candidate_protocol_sha256":
        sha(protocol_path),

    "candidate_count": len(candidates),

    "primary_baseline": "frozen_v4",

    "planned_episodes": 224,

    "planned_replays": 6048,

    "planned_control_steps": 7257600,

    "candidate_risk_sources": {

        "v4": "frozen deployment calibration",

        "v5": "parent-heldout calibration"
    },

    "selection_rule_for_next_step": [

        "All acceptance constraints must pass",

        "Maximize fallback reduction",

        "Minimize unsafe sensor-frames",

        "Minimize premature restorations",

        "Minimize healthy sensor withholding",

        "Candidate identifier as deterministic final tie-break"
    ],

    "selection_performed_in_this_step": False,

    "independent_test_observations_allowed": False
}

save(

    OUT / "optimization_execution_protocol.json",

    execution_protocol
)


print("===== LOADING FROZEN PREDICTORS =====")

selection = load(

    EVALUATION / "selected_candidate.json"
)

assert selection["development_gate_passed"]

assert selection["selected_candidate"] == "v5_combined"

v4_path = ROOT / "Models/v4/selected_predictor.joblib"

v5_path = ROOT / selection["candidate_checkpoint"]

assert sha(v5_path) == selection["candidate_sha256"]

v4_calibration_path = (
    ROOT /
    "Models/v4/calibration.json"
)

v5_calibration_path = (
    ROOT /
    selection["calibration_path"]
)

v4_calibration = load(v4_calibration_path)

v5_calibration = load(v5_calibration_path)

assert v5_calibration["model_sha256"] == sha(v5_path)

parent_folds_path = EVALUATION / "parent_folds.json"

parent_folds = load(parent_folds_path)

v4 = joblib.load(v4_path)

v5 = joblib.load(v5_path)

expected_features = list(
    feature_names("target_cross")
)

for checkpoint in (v4, v5):

    assert checkpoint["variant"] == "target_cross"

    assert list(

        checkpoint["feature_names"]

    ) == expected_features

frozen_v4 = load(

    ROOT /

    "Configs/v4/frozen_recovery_policy.json"
)

baseline_parameters = frozen_v4[
    "configuration"
]["parameters"]

assert baseline_parameters["dwell_frames"] == 5

assert np.isclose(

    baseline_parameters["risk_threshold"],

    0.20
)

print("[PASS] Frozen predictors and calibration verified")


def calibrate(p, config):

    p = np.asarray(p, dtype=float)

    if config["method"] == "identity":

        return p.copy()

    assert config["method"] == "platt"

    p = np.clip(
        p,
        1e-6,
        1 - 1e-6
    )

    return expit(

        config["coefficient"]

        * np.log(p / (1 - p))

        + config["intercept"]
    )


input_hashes = {}

for path in list(SOURCES.values()) + [

    v4_path,

    v5_path,

    v4_calibration_path,

    v5_calibration_path,

    parent_folds_path,

    EVALUATION / "selected_candidate.json",

    EVALUATION / "matched_validation_predictions.csv.gz",

    PREVIOUS / "episode_recovery_results.csv",

    ROOT / "Configs/v4/frozen_recovery_policy.json",

    ROOT / "Scripts/recovery_supervisor.py",

    ROOT / "Scripts/recurrence_memory.py",

    ROOT / "Scripts/v4/recurrence_hazard_features.py",

    protocol_path

]:

    input_hashes[
        str(path.relative_to(ROOT))
    ] = sha(path)


print("===== LOADING DEVELOPMENT MANIFESTS =====")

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

assert set(manifest["domain"]) == {

    "historical",

    "mixed_motion"
}

print("[PASS] Only development validation episodes selected")


print("===== LOADING MATCHED DEVELOPMENT PREDICTIONS =====")

matched = pd.read_csv(

    EVALUATION /

    "matched_validation_predictions.csv.gz",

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

    for name, table in matched.groupby(
        "episode_id"
    )
}


def checked_path(entry, field):

    path = (

        ROOT / entry[field]

    ).resolve()

    relative = path.relative_to(ROOT)

    assert relative.parts[:2] == (

        "Datasets",

        "processed"
    )

    assert not any(

        word in part.lower()

        for part in relative.parts

        for word in ("independent", "test")

    ), relative

    digest = sha(path)

    expected_field = field.replace(

        "_path",

        "_sha256"
    )

    expected = entry.get(expected_field)

    if expected is not None and pd.notna(expected):

        assert digest == expected, path

    input_hashes[str(relative)] = digest

    return path


def replay(

    entry,

    observed,

    active,

    onset,

    risk4,

    risk5,

    name,

    configuration=None

):

    baseline = name == "frozen_v4"

    if baseline:

        policy = RecoverySupervisor(

            **baseline_parameters
        )

    else:

        policy = AdaptiveRecoverySupervisor(

            **configuration
        )

    n = len(observed)

    quarantined = np.zeros(

        (n, 3),

        dtype=bool
    )

    restored = np.zeros_like(quarantined)

    rescue = np.zeros_like(quarantined)

    standard = np.zeros_like(quarantined)

    blocked_risk = 0

    blocked_dwell = 0

    blocked_unknown = 0

    recurrent_frames = 0

    replay_started = time.perf_counter()


    # Policy decisions use observations and
    # predictions only. Oracle labels are excluded
    # from the supervisor interface.

    for t in range(n):

        if baseline:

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

            diagnostics = decision["diagnostics"]

            rescue[t] = diagnostics["rescue_restored"]

            standard[t] = diagnostics["standard_restored"]

            blocked_risk += int(

                diagnostics["blocked_ordinary_risk"].sum()
            )

            blocked_dwell += int(

                diagnostics["blocked_standard_dwell"].sum()
            )

            blocked_unknown += int(

                diagnostics["blocked_unknown_risk"].sum()
            )

            recurrent_frames += int(

                diagnostics["recurrent_sensor"].sum()
            )

        quarantined[t] = decision["quarantined"]

        restored[t] = decision["restored"]


    replay_seconds = (

        time.perf_counter() - replay_started
    )


    # Evaluation occurs after policy execution.

    observable_faults_trusted = int(

        (observed & ~quarantined).sum()
    )

    assert observable_faults_trusted == 0

    assert not np.any(

        restored & observed
    )

    assert not np.any(

        restored & quarantined
    )

    assert np.all(

        rescue.sum(axis=1) <= 1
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

    if baseline:

        assert not np.any(

            restored & ~known4
        )

        standard = restored.copy()

    else:

        assert not np.any(

            restored & ~(known4 & known5)
        )

        assert np.array_equal(

            restored,

            rescue | standard
        )

        assert not np.any(

            rescue & standard
        )


    future = np.zeros_like(

        onset,

        dtype=bool
    )

    for lag in range(1, 21):

        future[:-lag] |= onset[lag:]

    premature = int(

        (

            restored[:-20]

            & future[:-20]

        ).sum()
    )

    evaluable = int(

        restored[:-20].sum()
    )

    assert premature <= evaluable

    unavailable = quarantined.sum(axis=1)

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
            int((active & ~quarantined).sum()),

        "withheld":
            int((~active & quarantined).sum()),

        "observable_withheld":
            int((~observed & quarantined).sum()),

        "observable_faults_trusted":
            observable_faults_trusted,

        "premature": premature,

        "evaluable": evaluable,

        "normal_frames":
            int((unavailable == 0).sum()),

        "degraded_frames":
            int((unavailable == 1).sum()),

        "fallback_frames":
            int((unavailable >= 2).sum()),

        "standard_restorations":
            int(standard.sum()),

        "rescue_restorations":
            int(rescue.sum()),

        "blocked_ordinary_risk":
            blocked_risk,

        "blocked_standard_dwell":
            blocked_dwell,

        "blocked_unknown_risk":
            blocked_unknown,

        "recurrent_sensor_frames":
            recurrent_frames,

        "replay_seconds":
            replay_seconds
    }


print("===== EXECUTING MATCHED RECOVERY OPTIMIZATION =====")

rows = []

verified_predictions = 0

for number, entry in enumerate(

    manifest.to_dict("records"),

    start=1
):

    observation_path = checked_path(

        entry,

        "observation_path"
    )

    label_path = checked_path(

        entry,

        "label_path"
    )

    with np.load(

        observation_path,

        allow_pickle=False

    ) as file:

        x = file["x"]

    with np.load(

        label_path,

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

    assert active.shape == onset.shape == (n, 3)

    assert np.isfinite(x).all()

    observed = observable_faults(x)

    t = np.repeat(

        np.arange(59, n),

        3
    )

    s = np.tile(

        np.arange(3),

        n - 59
    )


    # Reconstruct complete score arrays.
    # The saved prediction table contains only
    # eligible targets and must not substitute
    # for full-frame recovery inference.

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

        (n, 3),

        np.nan
    )

    risk5 = np.full(

        (n, 3),

        np.nan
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

        parent_folds[
            entry["parent_episode_id"]
        ]
    )

    for j, sensor in enumerate(SENSORS):

        mask = s == j

        configuration = v5_calibration[

            "folds"

        ][fold][sensor]

        risk5[

            t[mask],

            j

        ] = calibrate(

            p5[mask],

            configuration
        )


    if entry["episode_id"] in matched_groups:

        expected = matched_groups[

            entry["episode_id"]
        ]

        et = expected["frame"].to_numpy(

            dtype=int
        )

        es = expected["sensor_index"].to_numpy(

            dtype=int
        )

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
            ), (

                entry["episode_id"],

                column
            )

        verified_predictions += len(expected)


    rows.append(

        replay(

            entry,

            observed,

            active,

            onset,

            risk4,

            risk5,

            "frozen_v4"
        )
    )

    for name, configuration in candidates.items():

        rows.append(

            replay(

                entry,

                observed,

                active,

                onset,

                risk4,

                risk5,

                name,

                configuration
            )
        )


    if number % 5 == 0 or number == 224:

        pd.DataFrame(rows).to_csv(

            OUT / "optimization_progress.csv",

            index=False
        )

        print(

            "Episodes:",

            number,

            "/ 224",

            "| Replays:",

            len(rows),

            "/ 6048",

            "| Elapsed seconds:",

            round(
                time.perf_counter() - started,
                1
            ),

            flush=True
        )


assert verified_predictions == 359569

results = pd.DataFrame(rows)

assert len(results) == 6048

assert results["frames"].sum() == 7257600

assert results["observable_faults_trusted"].sum() == 0

assert not results.duplicated([

    "episode_id",

    "policy"

]).any()

assert (

    results.groupby("episode_id")["policy"]

    .nunique() == 27

).all()

results.to_csv(

    OUT / "matched_adaptive_replays.csv",

    index=False
)

print("[PASS] All matched predictions reconstructed")
print("[PASS] All planned policy replays completed")


print("===== VERIFYING EXACT V4 BASELINE REPRODUCTION =====")

old = pd.read_csv(

    PREVIOUS / "episode_recovery_results.csv"
)

old = old[

    old["policy"] == "frozen_v4"

].set_index("episode_id").sort_index()

new = results[

    results["policy"] == "frozen_v4"

].set_index("episode_id").sort_index()

metrics = [

    "frames",

    "unsafe",

    "withheld",

    "premature",

    "evaluable",

    "normal_frames",

    "fallback_frames"
]

pd.testing.assert_frame_equal(

    old[metrics],

    new[metrics],

    check_dtype=False
)

assert new["unsafe"].sum() == 3293

assert new["withheld"].sum() == 92469

assert new["fallback_frames"].sum() == 37043

print("[PASS] Frozen V4 reproduced across all 224 episodes")


print("===== CALCULATING OPTIMIZATION RESULTS =====")

numeric = metrics + [

    "degraded_frames",

    "observable_withheld",

    "observable_faults_trusted",

    "standard_restorations",

    "rescue_restorations",

    "blocked_ordinary_risk",

    "blocked_standard_dwell",

    "blocked_unknown_risk",

    "recurrent_sensor_frames"
]

comparison = results.groupby(

    "policy"

)[numeric].sum()

comparison["normal_rate"] = (

    comparison["normal_frames"]

    / comparison["frames"]
)

comparison["fallback_rate"] = (

    comparison["fallback_frames"]

    / comparison["frames"]
)

comparison["premature_rate"] = (

    comparison["premature"]

    / comparison["evaluable"].replace(
        0, np.nan
    )
)

baseline = comparison.loc["frozen_v4"]

comparison["fallback_reduction_pp"] = (

    baseline["fallback_rate"]

    - comparison["fallback_rate"]

) * 100

comparison["unsafe_difference"] = (

    comparison["unsafe"]

    - baseline["unsafe"]
)

comparison["withheld_difference"] = (

    comparison["withheld"]

    - baseline["withheld"]
)

comparison["premature_difference"] = (

    comparison["premature"]

    - baseline["premature"]
)


print("===== VERIFYING SAFETY CONSTRAINTS =====")

parent = results.groupby(

    ["parent_episode_id", "policy"]

)["unsafe"].sum().unstack("policy")

domain = results.groupby(

    ["dataset", "scenario", "policy"]

)["unsafe"].sum().unstack("policy")

assert not parent.isna().any().any()

assert not domain.isna().any().any()

parent_difference = parent.subtract(

    parent["frozen_v4"],

    axis=0
)

domain_difference = domain.subtract(

    domain["frozen_v4"],

    axis=0
)

broad = results.groupby(

    ["domain", "policy"]

)[["fallback_frames", "frames"]].sum()

broad["fallback_rate"] = (

    broad["fallback_frames"]

    / broad["frames"]
)

broad_rate = broad[

    "fallback_rate"

].unstack("policy")

broad_difference = broad_rate.subtract(

    broad_rate["frozen_v4"],

    axis=0
)

parent_difference.to_csv(

    OUT / "parent_unsafe_differences.csv"
)

domain_difference.to_csv(

    OUT / "fault_domain_unsafe_differences.csv"
)

broad_difference.to_csv(

    OUT / "broad_domain_fallback_differences.csv"
)


gates = pd.DataFrame(

    index=comparison.index
)

gates["aggregate_safety"] = (

    comparison["unsafe"]

    <= baseline["unsafe"]
)

gates["parent_safety"] = (

    parent_difference <= 0

).all(axis=0)

gates["fault_domain_safety"] = (

    domain_difference <= 0

).all(axis=0)

gates["healthy_withholding"] = (

    comparison["withheld"]

    <= baseline["withheld"]
)

gates["premature_count"] = (

    comparison["premature"]

    <= baseline["premature"]
)

gates["premature_rate"] = (

    comparison["premature_rate"]

    <= baseline["premature_rate"]
)

gates["normal_availability"] = (

    comparison["normal_rate"]

    >= baseline["normal_rate"]
)

gates["fallback_improvement"] = (

    comparison["fallback_reduction_pp"]

    >= protocol["minimum_fallback_reduction_pp"]
)

gates["broad_domain_availability"] = (

    broad_difference <= 0

).all(axis=0)

gates["observable_fault_quarantine"] = (

    comparison["observable_faults_trusted"]

    == 0
)

gates["failed_constraints"] = (

    ~gates

).sum(axis=1)

constraint_names = [

    column

    for column in gates.columns

    if column != "failed_constraints"
]

gates["failed_constraint_names"] = [

    ";".join(

        column

        for column in constraint_names

        if not bool(row[column])
    )

    for _, row in gates.iterrows()
]

gates["feasible"] = (

    gates["failed_constraints"] == 0
)

comparison = comparison.join(

    gates[["failed_constraints", "feasible"]]
)

comparison.to_csv(

    OUT / "adaptive_policy_comparison.csv"
)

gates.to_csv(

    OUT / "candidate_acceptance_gates.csv"
)


candidates_only = comparison.drop(

    index="frozen_v4"
)

assert len(candidates_only) == 26

feasible = candidates_only[

    candidates_only["feasible"]
].copy()

feasible = feasible.reset_index().sort_values(

    [

        "fallback_reduction_pp",

        "unsafe",

        "premature",

        "withheld",

        "policy"
    ],

    ascending=[

        False,

        True,

        True,

        True,

        True
    ]
)

feasible.to_csv(

    OUT / "feasible_candidate_ranking.csv",

    index=False
)

print("===== DEVELOPMENT OPTIMIZATION RESULTS =====")

print(

    comparison[[

        "normal_rate",

        "fallback_rate",

        "unsafe",

        "withheld",

        "premature",

        "fallback_reduction_pp",

        "failed_constraints",

        "feasible"

    ]].sort_values(

        "fallback_rate"

    ).round(5).to_string()
)


print("===== FINAL SOURCE INTEGRITY CHECK =====")

verify(input_hashes)

verify(implementation_hashes)

save(

    OUT / "source_hashes.json",

    input_hashes | implementation_hashes
)

best_availability = candidates_only.loc[

    candidates_only["fallback_rate"].idxmin()
]

report = {

    "completed_implementation_step": 109,

    "development_parents": 16,

    "development_fault_episodes": 224,

    "adaptive_candidate_configurations": 26,

    "compared_policies": 27,

    "matched_replays": len(results),

    "total_replayed_control_steps":

        int(results["frames"].sum()),

    "matched_prediction_targets_verified":

        verified_predictions,

    "exact_v4_baseline_reproduction": True,

    "feasible_candidates": len(feasible),

    "development_feasible_candidate_found":

        len(feasible) > 0,

    "baseline_fallback_rate":

        float(baseline["fallback_rate"]),

    "baseline_unsafe_sensor_frames":

        int(baseline["unsafe"]),

    "lowest_fallback_candidate_diagnostic_only":

        str(best_availability.name),

    "lowest_candidate_fallback_rate":

        float(best_availability["fallback_rate"]),

    "lowest_fallback_candidate_failed_constraints":

        int(best_availability["failed_constraints"]),

    "best_feasible_fallback_reduction_pp":

        float(feasible.iloc[0]["fallback_reduction_pp"])

        if len(feasible)

        else None,

    "observable_faults_trusted": 0,

    "candidate_parameters_changed": False,

    "new_policy_selected": False,

    "recovery_availability_resolved": False,

    "independent_test_observations_loaded": False,

    "acceptance_constraints_relaxed": False,

    "predictor_models_retrained": False,

    "new_carla_simulations_executed": 0,

    "deployment_approved": False,

    "real_world_safety_certified": False,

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

if len(feasible):

    print(
        "[PASS] Feasible adaptive recovery candidates found"
    )

    print(
        "[INFO] Final development selection deferred to Step 110"
    )

else:

    print(
        "[INFO] No candidate satisfies every acceptance constraint"
    )

    print(
        "[INFO] Frozen V4 recovery remains retained"
    )

print("=" * 65)

print("STEP 109 ADAPTIVE RECOVERY OPTIMIZATION COMPLETED")

print("=" * 65)

