import sys
import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

OUT = ROOT / "Results/v5_extension/recovery_root_cause"

OUT.mkdir(parents=True, exist_ok=True)


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def write_json(path, payload):

    Path(path).write_text(
        json.dumps(payload, indent=2)
    )


print("===== VERIFYING REFERENCE IMPLEMENTATION =====")

REFERENCE = (
    ROOT /
    "Results/v5_extension/reference_validation"
)

reference_report = json.loads(
    (REFERENCE / "verification.json").read_text()
)

assert reference_report["completed_implementation_step"] == 106

assert reference_report["all_implementation_checks_passed"]

assert reference_report["worker_protocol_smoke_test_passed"]

reference_hashes = json.loads(
    (
        REFERENCE /
        "reference_artifact_hashes.json"
    ).read_text()
)

for name, expected in reference_hashes.items():

    assert sha(ROOT / name) == expected, name

print("[PASS] Reference model and implementation unchanged")


print("===== DISCOVERING DEVELOPMENT EVIDENCE =====")

wanted = {
    "85",
    "86",
    "87",
    "88E",
    "88F"
}

found = {step: [] for step in wanted}

for path in (
    ROOT / "Results/v5"
).rglob("verification.json"):

    relative = str(
        path.relative_to(ROOT)
    ).lower()

    if any(
        word in relative
        for word in ("independent", "final", "live")
    ):
        continue

    try:

        record = json.loads(
            path.read_text()
        )

    except (ValueError, OSError):

        continue

    step = str(
        record.get(
            "completed_implementation_step",
            ""
        )
    )

    if step in wanted:

        found[step].append(path)


reports = {}

directories = {}

input_hashes = {}

for step in sorted(wanted):

    assert len(found[step]) == 1, (
        step,
        [str(path) for path in found[step]]
    )

    path = found[step][0]

    report = json.loads(path.read_text())

    assert report["all_implementation_checks_passed"]

    for key in (
        "independent_test_loaded",
        "independent_test_observations_loaded"
    ):

        if key in report:
            assert not report[key], (step, key)

    reports[step] = report

    directories[step] = path.parent

    input_hashes[
        str(path.relative_to(ROOT))
    ] = sha(path)

    print("[PASS] Step", step, "|", path.parent.name)


print("===== ANALYZING RISK GATE DIAGNOSTICS =====")

diagnostic = reports["85"]

risk_blocks = int(
    diagnostic[
        "frozen_v4_high_risk_blocked_sensor_frames"
    ]
)

dwell_blocks = int(
    diagnostic[
        "frozen_v4_dwell_blocked_sensor_frames"
    ]
)

unknown_blocks = int(
    diagnostic[
        "frozen_v4_unknown_risk_blocked_sensor_frames"
    ]
)

total_blocks = (
    risk_blocks
    + dwell_blocks
    + unknown_blocks
)

assert total_blocks > 0

risk_share = (
    100 * risk_blocks / total_blocks
)

ablation_fallback_gain = 100 * (

    diagnostic["frozen_v4_fallback_rate"]

    - diagnostic["dwell_only_fallback_rate"]
)

ablation_unsafe_increase = (

    diagnostic["dwell_only_unsafe_frames"]

    - diagnostic["frozen_v4_unsafe_frames"]
)

block_summary = {

    "high_risk_blocked_sensor_frames":
        risk_blocks,

    "dwell_blocked_sensor_frames":
        dwell_blocks,

    "unknown_risk_blocked_sensor_frames":
        unknown_blocks,

    "high_risk_share_of_recorded_block_reasons_percent":
        risk_share,

    "risk_gate_decisive_fallback_frames":
        diagnostic[
            "frozen_v4_risk_gate_decisive_fallback_frames"
        ],

    "dwell_only_fallback_reduction_pp":
        ablation_fallback_gain,

    "dwell_only_additional_unsafe_sensor_frames":
        ablation_unsafe_increase,

    "scope":
        "Historical development-only diagnostic replay",

    "removing_risk_gate_approved": False
}

write_json(
    OUT / "risk_gate_root_cause.json",
    block_summary
)

print(json.dumps(block_summary, indent=2))


print("===== ANALYZING V5 RECOVERY CANDIDATES =====")

source = directories["88F"]

comparison_path = (
    source / "policy_comparison.csv"
)

required = {

    "policy",

    "frames",

    "unsafe",

    "withheld",

    "premature",

    "evaluable",

    "normal_frames",

    "fallback_frames"
}


if not comparison_path.is_file():

    candidates = []

    for path in source.glob("*.csv"):

        columns = set(
            pd.read_csv(path, nrows=0).columns
        )

        if required.issubset(columns):

            table = pd.read_csv(path)

            if (
                len(table) == 10
                and table["policy"].nunique() == 10
            ):

                candidates.append(path)

    assert len(candidates) == 1, candidates

    comparison_path = candidates[0]


comparison = pd.read_csv(comparison_path)

assert required.issubset(comparison.columns)

assert len(comparison) == 10

assert comparison["policy"].nunique() == 10

assert (
    comparison["frames"] == 268800
).all()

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

comparison = comparison.set_index("policy")

baseline = comparison.loc["frozen_v4"]

assert int(baseline["unsafe"]) == 3293

assert int(baseline["withheld"]) == 92469

assert int(baseline["frames"]) == 268800


for metric in (
    "unsafe",
    "withheld",
    "premature",
    "premature_rate",
    "normal_rate",
    "fallback_rate"
):

    comparison[
        metric + "_difference_vs_v4"
    ] = comparison[metric] - baseline[metric]


comparison["fallback_reduction_pp"] = 100 * (

    baseline["fallback_rate"]

    - comparison["fallback_rate"]
)

comparison["aggregate_unsafe_not_increased"] = (
    comparison["unsafe"] <= baseline["unsafe"]
)

comparison["withholding_not_increased"] = (
    comparison["withheld"] <= baseline["withheld"]
)

comparison["normal_rate_not_decreased"] = (
    comparison["normal_rate"] >= baseline["normal_rate"]
)

comparison["premature_count_not_increased"] = (
    comparison["premature"] <= baseline["premature"]
)

comparison["premature_rate_not_increased"] = (
    comparison["premature_rate"] <= baseline["premature_rate"]
)

comparison["fallback_gain_at_least_one_pp"] = (
    comparison["fallback_reduction_pp"] >= 1.0
)

comparison.to_csv(
    OUT / "v5_candidate_root_cause.csv"
)

input_hashes[
    str(comparison_path.relative_to(ROOT))
] = sha(comparison_path)

print(
    comparison[[
        "unsafe_difference_vs_v4",
        "withheld_difference_vs_v4",
        "fallback_reduction_pp",
        "premature_difference_vs_v4"
    ]].round(4).to_string()
)


print("===== DISCOVERING MATCHED EPISODE RESULTS =====")

episode_required = required | {

    "episode_id",

    "parent_episode_id",

    "dataset",

    "scenario"
}

episode_candidates = []

for path in source.glob("*.csv"):

    columns = set(
        pd.read_csv(path, nrows=0).columns
    )

    if episode_required.issubset(columns):

        table = pd.read_csv(path)

        if (

            len(table) == 2240

            and table["policy"].nunique() == 10

            and table["episode_id"].nunique() == 224

        ):

            episode_candidates.append(path)


assert len(episode_candidates) == 1, {

    "matching_files": [
        str(path)
        for path in episode_candidates
    ],

    "available_files": [
        path.name
        for path in source.glob("*.csv")
    ]
}

episode_path = episode_candidates[0]

episodes = pd.read_csv(episode_path)

assert not episodes.duplicated(
    ["episode_id", "policy"]
).any()

assert episodes["parent_episode_id"].nunique() == 16

assert (
    episodes.groupby("episode_id")["policy"]
    .nunique() == 10
).all()

input_hashes[
    str(episode_path.relative_to(ROOT))
] = sha(episode_path)

print("[PASS] All 2240 matched development replays verified")


print("===== VERIFYING AGGREGATE CONSISTENCY =====")

for column in (

    "frames",

    "unsafe",

    "withheld",

    "premature",

    "evaluable",

    "normal_frames",

    "fallback_frames"
):

    reconstructed = episodes.groupby(
        "policy"
    )[column].sum()

    pd.testing.assert_series_equal(

        reconstructed.sort_index(),

        comparison[column].sort_index(),

        check_names=False,

        check_dtype=False
    )

print("[PASS] Episode metrics match saved summaries")


print("===== ANALYZING PARENT-LEVEL SAFETY =====")

parent = episodes.groupby(

    ["parent_episode_id", "policy"]

)["unsafe"].sum().unstack("policy")

assert not parent.isna().any().any()

parent_difference = parent.subtract(

    parent["frozen_v4"],

    axis=0
)

parent_difference.to_csv(
    OUT / "parent_unsafe_differences.csv"
)


print("===== ANALYZING FAULT-DOMAIN SAFETY =====")

domain = episodes.groupby(

    ["dataset", "scenario", "policy"]

)["unsafe"].sum().unstack("policy")

assert not domain.isna().any().any()

domain_difference = domain.subtract(

    domain["frozen_v4"],

    axis=0
)

domain_difference.to_csv(
    OUT / "domain_unsafe_differences.csv"
)


gates = [

    "aggregate_unsafe_not_increased",

    "withholding_not_increased",

    "normal_rate_not_decreased",

    "premature_count_not_increased",

    "premature_rate_not_increased",

    "fallback_gain_at_least_one_pp"
]

comparison["parent_safety_gate"] = (

    parent_difference <= 0

).all(axis=0)

comparison["domain_safety_gate"] = (

    domain_difference <= 0

).all(axis=0)

comparison["parents_with_unsafe_increase"] = (

    parent_difference > 0

).sum(axis=0)

comparison["domains_with_unsafe_increase"] = (

    domain_difference > 0

).sum(axis=0)

gates += [

    "parent_safety_gate",

    "domain_safety_gate"
]

comparison["reconstructed_feasible"] = (

    comparison[gates].all(axis=1)
)

comparison.to_csv(
    OUT / "recovery_constraint_failure_matrix.csv"
)

new_candidates = comparison.drop(
    index="frozen_v4"
)

assert len(new_candidates) == 9

assert int(
    new_candidates["reconstructed_feasible"].sum()
) == 0

print(
    comparison[

        gates + [
            "parents_with_unsafe_increase",
            "domains_with_unsafe_increase",
            "reconstructed_feasible"
        ]

    ].to_string()
)


print("===== MATCHING REFERENCE AND V4 DEVELOPMENT RESULTS =====")

matched_path = (
    REFERENCE /
    "matched_validation_replays.csv"
)

reference = pd.read_csv(matched_path)

reference = reference[
    reference["policy"] == "dynamic_simplex_reference"
].copy()

v4 = episodes[
    episodes["policy"] == "frozen_v4"
].copy()

keys = [

    "episode_id",

    "parent_episode_id",

    "dataset",

    "scenario"
]

assert not reference.duplicated(keys).any()

assert not v4.duplicated(keys).any()

matched = v4.merge(

    reference,

    on=keys,

    suffixes=("_v4", "_reference"),

    how="outer",

    validate="one_to_one",

    indicator=True
)

assert len(matched) == 224

assert (
    matched["_merge"] == "both"
).all()

assert (
    matched["frames_v4"]
    == matched["frames_reference"]
).all()

matched["unsafe_difference"] = (

    matched["unsafe_reference"]

    - matched["unsafe_v4"]
)

matched["withheld_difference"] = (

    matched["withheld_reference"]

    - matched["withheld_v4"]
)

matched["fallback_difference"] = (

    matched["fallback_frames_reference"]

    - matched["fallback_frames_v4"]
)

matched.to_csv(
    OUT / "matched_reference_v4_analysis.csv",
    index=False
)

input_hashes[
    str(matched_path.relative_to(ROOT))
] = sha(matched_path)

total_frames = int(
    matched["frames_v4"].sum()
)

reference_summary = {

    "matched_development_episodes": len(matched),

    "matched_control_frames_per_policy": total_frames,

    "reference_unsafe_difference":
        int(matched["unsafe_difference"].sum()),

    "reference_healthy_withheld_difference":
        int(matched["withheld_difference"].sum()),

    "reference_fallback_reduction_pp":
        float(
            -100
            * matched["fallback_difference"].sum()
            / total_frames
        ),

    "reference_normal_rate_difference_pp":
        float(
            100
            * (
                matched["normal_frames_reference"].sum()
                - matched["normal_frames_v4"].sum()
            )
            / total_frames
        ),

    "reference_superiority_established": False,

    "scope":
        "Matched development replay; descriptive comparison"
}

write_json(

    OUT / "reference_availability_tradeoff.json",

    reference_summary
)

print(json.dumps(
    reference_summary,
    indent=2
))


print("===== DOCUMENTING ROOT CAUSES =====")

causes = [

    {

        "root_cause":
            "Risk-based restoration blocking",

        "evidence":
            str(risk_blocks)
            + " historical high-risk blocked sensor-frames",

        "priority":
            "high",

        "interpretation":
            "Risk gating contributes materially to fallback; "
            "removing it increases unsafe sensor exposure."
    },

    {

        "root_cause":
            "Fixed dwell and fixed risk threshold",

        "evidence":
            str(dwell_blocks)
            + " historical dwell-blocked sensor-frames",

        "priority":
            "high",

        "interpretation":
            "A fixed policy may not accommodate different "
            "recovery conditions; adaptive alternatives require testing."
    },

    {

        "root_cause":
            "Parent and fault-domain heterogeneity",

        "evidence":
            "No previous V5 recovery candidate passed all "
            "reconstructed acceptance constraints",

        "priority":
            "high",

        "interpretation":
            "Aggregate improvement can conceal localized "
            "unsafe sensor exposure."
    },

    {

        "root_cause":
            "Prediction improvement does not guarantee "
            "recovery improvement",

        "evidence":
            "V5 predictor passed development selection; "
            "all nine recovery configurations were rejected",

        "priority":
            "high",

        "interpretation":
            "Predictive quality and operational recovery "
            "performance must be evaluated separately."
    },

    {

        "root_cause":
            "Availability and safety trade-off",

        "evidence":
            "Reference policy reduces fallback while increasing "
            "aggregate unsafe sensor-frames",

        "priority":
            "high",

        "interpretation":
            "Availability optimization requires explicit "
            "safety constraints."
    }
]

pd.DataFrame(causes).to_csv(
    OUT / "root_cause_summary.csv",
    index=False
)


print("===== PREPARING ADAPTIVE SUPERVISOR SOURCE AUDIT =====")

audit = Path(
    "/mnt/a/Autonomous_Recovery_Research/"
    "step107_adaptive_recovery_source_audit.txt"
)

relevant_scripts = []

keywords = (

    "matched_validation_predictions",

    "v5_combined",

    "parent_safety_gate",

    "domain_safety_gate",

    "recovery_conditioned",

    "cross_fitted"
)

for path in (
    ROOT / "Scripts/v5"
).glob("*.py"):

    content = path.read_text(
        errors="replace"
    )

    if any(
        keyword in content
        for keyword in keywords
    ):

        if any(

            item in path.name.lower()

            for item in (
                "independent",
                "final",
                "statistics",
                "publication",
                "package"
            )
        ):
            continue

        relevant_scripts.append(path)


with audit.open("w") as file:

    file.write(
        "STEP 107 ADAPTIVE RECOVERY SOURCE AUDIT\n\n"
    )

    for step in sorted(wanted):

        folder = directories[step]

        file.write(
            "\n===== STEP " + step + " EVIDENCE =====\n"
        )

        file.write(
            str(folder.relative_to(ROOT)) + "\n"
        )

        file.write(
            json.dumps(reports[step], indent=2)
        )

        for path in sorted(folder.glob("*.csv*")):

            columns = list(
                pd.read_csv(path, nrows=0).columns
            )

            file.write(
                "\nFILE: "
                + str(path.relative_to(ROOT))
                + "\n"
            )

            file.write(
                json.dumps(columns, indent=2)
                + "\n"
            )


    files = [

        ROOT / "Scripts/recovery_supervisor.py",

        ROOT / "Scripts/recurrence_memory.py",

        ROOT / "Scripts/v5/streaming_hazard.py",

        ROOT / "Scripts/v5/vehicle_recovery_worker.py"
    ]

    files += relevant_scripts

    for path in sorted(set(files)):

        if not path.is_file():
            continue

        file.write(
            "\n===== SOURCE: "
            + str(path.relative_to(ROOT))
            + " =====\n"
        )

        file.write(
            path.read_text(errors="replace")
            + "\n"
        )

    file.write(
        "\n===== V5 CANDIDATE GATES =====\n"
    )

    file.write(comparison.to_string())

    file.write(
        "\n===== PARENT UNSAFE DIFFERENCES =====\n"
    )

    file.write(parent_difference.to_string())

    file.write(
        "\n===== DOMAIN UNSAFE DIFFERENCES =====\n"
    )

    file.write(domain_difference.to_string())

    file.write(
        "\n===== REFERENCE COMPARISON =====\n"
    )

    file.write(
        json.dumps(reference_summary, indent=2)
    )


print("[PASS] Adaptive recovery source audit exported")


print("===== VERIFYING INPUT ARTIFACT INTEGRITY =====")

for name, expected in input_hashes.items():

    assert sha(ROOT / name) == expected, name

for name, expected in reference_hashes.items():

    assert sha(ROOT / name) == expected, name

write_json(
    OUT / "source_hashes.json",
    input_hashes | reference_hashes
)


near_feasible = new_candidates.loc[
    "v5_d8_r0.20"
]

report = {

    "completed_implementation_step": 107,

    "development_parents": 16,

    "development_fault_episodes": 224,

    "previous_v5_candidates_analyzed": 9,

    "previous_matched_replays_verified": 2240,

    "matched_reference_comparison_episodes": 224,

    "reconstructed_feasible_candidates": 0,

    "root_causes_documented": len(causes),

    "high_risk_blocked_sensor_frames":
        risk_blocks,

    "dwell_blocked_sensor_frames":
        dwell_blocks,

    "risk_gate_decisive_fallback_frames":
        diagnostic[
            "frozen_v4_risk_gate_decisive_fallback_frames"
        ],

    "risk_gate_removal_additional_unsafe_frames":
        ablation_unsafe_increase,

    "near_feasible_v5_fallback_reduction_pp":
        float(
            near_feasible["fallback_reduction_pp"]
        ),

    "near_feasible_v5_unsafe_difference":
        int(
            near_feasible["unsafe_difference_vs_v4"]
        ),

    "near_feasible_v5_parent_regressions":
        int(
            near_feasible["parents_with_unsafe_increase"]
        ),

    "near_feasible_v5_domain_regressions":
        int(
            near_feasible["domains_with_unsafe_increase"]
        ),

    "reference_fallback_reduction_pp":
        reference_summary[
            "reference_fallback_reduction_pp"
        ],

    "reference_additional_unsafe_frames":
        reference_summary[
            "reference_unsafe_difference"
        ],

    "adaptive_supervisor_design_required": True,

    "adaptive_supervisor_implemented": False,

    "recovery_availability_resolved": False,

    "safety_constraints_relaxed": False,

    "new_policy_selected": False,

    "models_retrained": False,

    "independent_test_observations_loaded": False,

    "new_carla_simulations_executed": 0,

    "source_audit_exported": True,

    "previous_artifacts_unchanged": True,

    "all_implementation_checks_passed": True
}

write_json(
    OUT / "verification.json",
    report
)

print(json.dumps(report, indent=2))

print("=" * 65)
print("STEP 107 RECOVERY ROOT CAUSE ANALYSIS COMPLETED")
print("=" * 65)

