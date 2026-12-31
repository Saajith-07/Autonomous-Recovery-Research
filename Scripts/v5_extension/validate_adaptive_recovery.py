import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

SOURCE = (
    ROOT /
    "Results/v5_extension/adaptive_optimization"
)

OUT = (
    ROOT /
    "Results/v5_extension/adaptive_validation"
)

OUT.mkdir(parents=True, exist_ok=True)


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

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


print("===== VERIFYING STEP 109 EVIDENCE =====")

previous = load(
    SOURCE / "verification.json"
)

assert previous["completed_implementation_step"] == 109

assert previous["all_implementation_checks_passed"]

assert not previous["independent_test_observations_loaded"]

assert not previous["acceptance_constraints_relaxed"]

assert not previous["candidate_parameters_changed"]

protected = load(
    SOURCE / "source_hashes.json"
)

for name, expected in protected.items():

    assert sha(ROOT / name) == expected, name

print("[PASS] Optimization source artifacts unchanged")


protocol_path = (
    ROOT /
    "Configs/v5_extension/adaptive_recovery_protocol.json"
)

protocol = load(protocol_path)

execution = load(
    SOURCE /
    "optimization_execution_protocol.json"
)

assert sha(protocol_path) == execution[
    "candidate_protocol_sha256"
]

assert protocol["candidate_count"] == 26

assert protocol["minimum_fallback_reduction_pp"] == 1.0

print("[PASS] Frozen acceptance protocol verified")


input_paths = [

    SOURCE / "verification.json",

    SOURCE / "matched_adaptive_replays.csv",

    SOURCE / "adaptive_policy_comparison.csv",

    SOURCE / "candidate_acceptance_gates.csv",

    SOURCE / "feasible_candidate_ranking.csv",

    SOURCE / "optimization_execution_protocol.json",

    protocol_path
]

snapshot = {

    str(path.relative_to(ROOT)):
        sha(path)

    for path in input_paths
}


print("===== CHECKING MATCHED EXPERIMENT INTEGRITY =====")

rows = pd.read_csv(
    SOURCE / "matched_adaptive_replays.csv"
)

assert len(rows) == 6048

assert rows["policy"].nunique() == 27

assert rows["episode_id"].nunique() == 224

assert rows["parent_episode_id"].nunique() == 16

assert rows["frames"].sum() == 7257600

assert not rows.duplicated([

    "episode_id",

    "policy"
]).any()

assert (

    rows.groupby("episode_id")["policy"]
    .nunique() == 27

).all()

assert (

    rows.groupby("episode_id")["frames"]
    .nunique() == 1

).all()

assert set(rows["policy"]) == (

    set(protocol["candidates"])

    | {"frozen_v4"}
)

assert (

    rows["normal_frames"]

    + rows["degraded_frames"]

    + rows["fallback_frames"]

    == rows["frames"]

).all()

assert (

    rows["premature"] <= rows["evaluable"]

).all()

assert (

    rows["observable_faults_trusted"] == 0

).all()

print("[PASS] All 6048 matched policy replays verified")


print("===== RECONSTRUCTING POLICY METRICS =====")

metrics = [

    "frames",

    "unsafe",

    "withheld",

    "premature",

    "evaluable",

    "normal_frames",

    "fallback_frames",

    "observable_faults_trusted"
]

summary = rows.groupby("policy")[metrics].sum()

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

assert int(baseline["frames"]) == 268800

assert int(baseline["unsafe"]) == 3293

assert int(baseline["withheld"]) == 92469

assert int(baseline["fallback_frames"]) == 37043

assert int(baseline["premature"]) == 445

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


print("===== RECONSTRUCTING GROUP-LEVEL CONSTRAINTS =====")

parent = rows.pivot_table(

    index="parent_episode_id",

    columns="policy",

    values="unsafe",

    aggfunc="sum"
)

domain = rows.pivot_table(

    index=["dataset", "scenario"],

    columns="policy",

    values="unsafe",

    aggfunc="sum"
)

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

broad = rows.groupby([

    "domain",

    "policy"

])[["frames", "fallback_frames"]].sum()

broad_rate = (

    broad["fallback_frames"]

    / broad["frames"]

).unstack("policy")

broad_diff = broad_rate.sub(

    broad_rate["frozen_v4"],

    axis=0
)


print("===== RECONSTRUCTING ALL TEN ACCEPTANCE CONSTRAINTS =====")

gates = pd.DataFrame(
    index=summary.index
)

gates["aggregate_safety"] = (

    summary["unsafe"]

    <= baseline["unsafe"]
)

gates["parent_safety"] = (

    parent_diff <= 0

).all(axis=0)

gates["fault_domain_safety"] = (

    domain_diff <= 0

).all(axis=0)

gates["healthy_withholding"] = (

    summary["withheld"]

    <= baseline["withheld"]
)

gates["premature_count"] = (

    summary["premature"]

    <= baseline["premature"]
)

gates["premature_rate"] = (

    summary["premature_rate"]

    <= baseline["premature_rate"]
)

gates["normal_availability"] = (

    summary["normal_rate"]

    >= baseline["normal_rate"]
)

gates["fallback_improvement"] = (

    summary["fallback_reduction_pp"]

    >= protocol["minimum_fallback_reduction_pp"]
)

gates["broad_domain_availability"] = (

    broad_diff <= 0

).all(axis=0)

gates["observable_fault_quarantine"] = (

    summary["observable_faults_trusted"]

    == 0
)

constraint_names = list(gates.columns)

assert len(constraint_names) == 10

gates["failed_constraints"] = (

    ~gates[constraint_names]

).sum(axis=1)

gates["failed_constraint_names"] = [

    ";".join(

        name

        for name in constraint_names

        if not bool(row[name])
    )

    for _, row in gates.iterrows()
]

gates["feasible"] = (

    gates["failed_constraints"] == 0
)


print("===== COMPARING WITH STEP 109 RESULTS =====")

saved_gates = pd.read_csv(

    SOURCE / "candidate_acceptance_gates.csv"

).set_index("policy")

columns = constraint_names + [

    "failed_constraints",

    "feasible"
]

pd.testing.assert_frame_equal(

    gates[columns].sort_index(),

    saved_gates[columns].sort_index(),

    check_dtype=False
)

print("[PASS] All saved acceptance decisions reproduced")


comparison = summary.join(
    gates.rename(
        columns={
            "premature_rate": "premature_rate_gate"
        }
    )
)

comparison["parent_regressions"] = (

    parent_diff > 0

).sum(axis=0)

comparison["fault_domain_regressions"] = (

    domain_diff > 0

).sum(axis=0)

comparison["broad_domain_regressions"] = (

    broad_diff > 0

).sum(axis=0)

candidates = comparison.drop(
    index="frozen_v4"
).copy()

assert len(candidates) == 26


print("===== IDENTIFYING ACCEPTANCE BOTTLENECKS =====")

failure_counts = []

for name in constraint_names:

    failed = int(
        (~gates.loc[candidates.index, name]).sum()
    )

    failure_counts.append({

        "constraint": name,

        "failed_candidates": failed,

        "passed_candidates": 26 - failed
    })

bottlenecks = pd.DataFrame(
    failure_counts
).sort_values(

    "failed_candidates",

    ascending=False
)

bottlenecks.to_csv(

    OUT / "constraint_bottlenecks.csv",

    index=False
)

print(bottlenecks.to_string(index=False))


print("===== RANKING DEVELOPMENT CANDIDATES =====")

ranked = candidates.reset_index().sort_values(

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

print(

    ranked[[

        "policy",

        "fallback_reduction_pp",

        "unsafe_difference",

        "parent_regressions",

        "fault_domain_regressions",

        "failed_constraints",

        "failed_constraint_names"

    ]].round(4).to_string(index=False)
)


feasible = candidates[
    candidates["feasible"]
].reset_index().sort_values(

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

assert len(feasible) == previous["feasible_candidates"]


print("===== FINAL DEVELOPMENT POLICY DECISION =====")

if len(feasible):

    selected_name = str(
        feasible.iloc[0]["policy"]
    )

    selected_parameters = protocol[
        "candidates"
    ][selected_name]

    improved = True

else:

    selected_name = "frozen_v4"

    frozen = load(

        ROOT /

        "Configs/v4/frozen_recovery_policy.json"
    )

    selected_parameters = frozen[
        "configuration"
    ]["parameters"]

    improved = False


selected = comparison.loc[selected_name]

closest = ranked.iloc[0]

decision = {

    "implementation_step": 110,

    "selected_policy": selected_name,

    "selected_parameters": selected_parameters,

    "development_gate_passed": improved,

    "feasible_adaptive_candidates": len(feasible),

    "new_adaptive_policy_selected": improved,

    "retained_frozen_v4": not improved,

    "development_fallback_reduction_pp":

        float(selected["fallback_reduction_pp"]),

    "development_unsafe_sensor_frames":

        int(selected["unsafe"]),

    "closest_candidate_diagnostic_only":

        str(closest["policy"]),

    "closest_candidate_failed_constraints":

        int(closest["failed_constraints"]),

    "closest_candidate_rejection_reasons":

        str(closest["failed_constraint_names"]),

    "recovery_availability_resolved": False,

    "independent_live_v5_eligible_for_protocol_preparation":

        improved,

    "independent_live_v5_experiment_approved": False,

    "carla_pilot_required_for_any_new_policy": True,

    "independent_live_superiority_verified": False,

    "acceptance_constraints_relaxed": False,

    "deployment_approved": False,

    "real_world_safety_certified": False
}

decision_path = (

    ROOT /

    "Configs/v5_extension/adaptive_selection_decision.json"
)

save(
    decision_path,
    decision
)

save(
    OUT / "selection_decision.json",
    decision
)

comparison.to_csv(
    OUT / "validated_candidate_comparison.csv"
)

gates.to_csv(
    OUT / "reconstructed_acceptance_gates.csv"
)

parent_diff.to_csv(
    OUT / "validated_parent_unsafe_differences.csv"
)

domain_diff.to_csv(
    OUT / "validated_domain_unsafe_differences.csv"
)

broad_diff.to_csv(
    OUT / "validated_broad_domain_fallback.csv"
)


print("===== VERIFYING PRESERVATION OF EXPERIMENTAL EVIDENCE =====")

for name, expected in snapshot.items():

    assert sha(ROOT / name) == expected, name

for name, expected in protected.items():

    assert sha(ROOT / name) == expected, name

save(
    OUT / "source_hashes.json",
    snapshot
)

report = {

    "completed_implementation_step": 110,

    "validated_candidate_configurations": 26,

    "validated_matched_replays": 6048,

    "validated_control_steps": 7257600,

    "development_parents": 16,

    "development_fault_episodes": 224,

    "acceptance_constraints_reconstructed": 10,

    "all_saved_gate_decisions_reproduced": True,

    "feasible_adaptive_candidates": len(feasible),

    "selected_policy": selected_name,

    "new_adaptive_policy_selected": improved,

    "development_gate_passed": improved,

    "closest_candidate_diagnostic_only":

        str(closest["policy"]),

    "closest_candidate_failed_constraints":

        int(closest["failed_constraints"]),

    "closest_candidate_rejection_reasons":

        str(closest["failed_constraint_names"]),

    "closest_candidate_fallback_reduction_pp":

        float(closest["fallback_reduction_pp"]),

    "rejected_candidates_preserved":

        int((~candidates["feasible"]).sum()),

    "observable_faults_trusted": 0,

    "recovery_availability_resolved": False,

    "independent_live_v5_eligible_for_protocol_preparation":

        improved,

    "independent_live_v5_experiment_approved": False,

    "reference_carla_pilot_pending": True,

    "independent_test_observations_loaded": False,

    "acceptance_constraints_relaxed": False,

    "models_retrained": False,

    "previous_artifacts_unchanged": True,

    "real_world_safety_certified": False,

    "all_implementation_checks_passed": True
}

save(
    OUT / "verification.json",
    report
)


print(json.dumps(report, indent=2))

if improved:

    print(
        "[PASS] Development-qualified adaptive policy selected"
    )

else:

    print(
        "[INFO] No adaptive candidate passes every constraint"
    )

    print(
        "[INFO] Frozen V4 recovery policy retained"
    )

    print(
        "[BLOCKED] Optimized V5 live superiority experiment "
        "cannot proceed under the current acceptance protocol"
    )

print("=" * 65)

print("STEP 110 DEVELOPMENT POLICY VALIDATION COMPLETED")

print("=" * 65)

