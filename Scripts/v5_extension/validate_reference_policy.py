import sys
import json
import time
import hashlib

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT / "Scripts/v5_extension"))

from recurrence_memory import observable_faults
from recovery_supervisor import RecoverySupervisor

from dynamic_simplex_reference import (
    ObservableTransitionModel,
    DynamicSimplexReference,
    mask_from_flags
)

OUT = ROOT / "Results/v5_extension/reference_validation"

OUT.mkdir(parents=True, exist_ok=True)

def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


previous = json.loads(
    (
        ROOT /
        "Results/v5_extension/reference_implementation/verification.json"
    ).read_text()
)

assert previous["completed_implementation_step"] == 105
assert previous["all_implementation_checks_passed"]


source_hashes = json.loads(
    (
        ROOT /
        "Results/v5_extension/reference_implementation/source_hashes.json"
    ).read_text()
)

for name, expected in source_hashes.items():

    assert sha(ROOT / name) == expected, name

print("[PASS] Step 105 implementation unchanged")


configuration = json.loads(
    (
        ROOT /
        "Configs/v5_extension/reference_policy.json"
    ).read_text()
)

parameters = {

    key: configuration[key]

    for key in (
        "simulations",
        "horizon",
        "exploration",
        "discount",
        "performance_weight",
        "risk_weight",
        "switching_weight",
        "dwell_frames",
        "seed"
    )
}


print("===== DISCOVERING DEVELOPMENT MANIFESTS =====")

sources = {

    "original":
        ROOT /
        "Datasets/processed/research_dataset/dataset_manifest.csv",

    "v2_augmented":
        ROOT /
        "Datasets/processed/v2_augmentation/augmentation_manifest.csv",

    "v4_diverse":
        ROOT /
        "Datasets/processed/v4/diverse_faults/dataset_manifest.csv"
}


required = {
    "episode_id",
    "parent_episode_id",
    "split",
    "scenario",
    "observation_path",
    "label_path"
}

mixed_candidates = []

for path in (
    ROOT / "Datasets/processed/v5"
).rglob("*manifest*.csv"):

    relative = str(
        path.relative_to(ROOT)
    ).lower()

    if "mixed_motion" not in relative:
        continue

    if any(
        word in relative
        for word in ("independent", "final", "test")
    ):
        continue

    header = pd.read_csv(path, nrows=0)

    if required.issubset(header.columns):

        table = pd.read_csv(path)

        counts = table["split"].value_counts()

        if (
            counts.get("train", 0) == 96
            and counts.get("validation", 0) == 80
        ):

            mixed_candidates.append(path)


assert len(mixed_candidates) == 1, (
    "Could not uniquely identify the Step 88C "
    "mixed-motion development manifest: "
    + str(mixed_candidates)
)

sources["v5_mixed_motion"] = mixed_candidates[0]

tables = []

input_hashes = {}

for dataset, path in sources.items():

    assert path.is_file(), path

    table = pd.read_csv(path)

    assert required.issubset(table.columns), path

    # Filter before opening any observation arrays.

    table = table[
        table["split"].isin(
            ["train", "validation"]
        )
    ].copy()

    table["dataset"] = dataset

    tables.append(table)

    input_hashes[
        str(path.relative_to(ROOT))
    ] = sha(path)

    print(
        "[PASS]",
        dataset,
        "| Train:",
        int((table["split"] == "train").sum()),
        "| Validation:",
        int((table["split"] == "validation").sum())
    )


manifest = pd.concat(
    tables,
    ignore_index=True
)

assert not manifest["episode_id"].duplicated().any()

train = manifest[
    manifest["split"] == "train"
].copy()

validation = manifest[
    manifest["split"] == "validation"
].copy()

train_parents = set(train["parent_episode_id"])

validation_parents = set(
    validation["parent_episode_id"]
)

assert train_parents.isdisjoint(validation_parents)

assert len(train_parents) == 24
assert len(validation_parents) == 16
assert len(validation) == 224

assert not train["scenario"].str.startswith(
    "holdout", na=False
).any()

print("[PASS] Training and validation parents separated")
print("[PASS] Held-out fault families excluded from fitting")
print("[PASS] Previous independent test arrays excluded")


def verified_path(entry, field):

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

    ), relative

    digest = sha(path)

    hash_field = field.replace(
        "_path", "_sha256"
    )

    if hash_field in entry:

        expected = entry[hash_field]

        if pd.notna(expected):
            assert digest == expected, path

    input_hashes[str(relative)] = digest

    return path


def load_observations(entry):

    path = verified_path(
        entry, "observation_path"
    )

    with np.load(
        path, allow_pickle=False
    ) as file:

        x = file["x"]

    assert x.ndim == 3
    assert x.shape[1:] == (3, 5)

    assert np.isfinite(x).all()

    return observable_faults(x)


print("===== FITTING STOCHASTIC DEVELOPMENT MODEL =====")

training_episodes = []

for number, entry in enumerate(
    train.to_dict("records"),
    start=1
):

    training_episodes.append(
        load_observations(entry)
    )

    if number % 30 == 0:

        print(
            "Training episodes:",
            number,
            "/",
            len(train),
            flush=True
        )


transition_model = ObservableTransitionModel.fit(
    training_episodes,
    smoothing=configuration["transition_smoothing"]
)

expected_transitions = sum(
    len(episode) - 1
    for episode in training_episodes
)

assert transition_model.counts.sum() == expected_transitions

assert np.allclose(
    transition_model.matrix.sum(axis=1),
    1.0
)

assert np.isfinite(
    transition_model.matrix
).all()

model_path = (
    ROOT /
    "Models/v5_extension/reference_transition_model.json"
)

model_payload = transition_model.to_dict()

model_payload.update({

    "training_parent_count": len(train_parents),

    "training_episode_count": len(train),

    "training_transition_count": expected_transitions,

    "training_parents": sorted(train_parents),

    "validation_data_used_for_fitting": False,

    "independent_test_data_used": False
})

model_path.write_text(
    json.dumps(model_payload, indent=2)
)

print("[PASS] Training-only transition model fitted")

reloaded = json.loads(model_path.read_text())

model = ObservableTransitionModel(
    reloaded["counts"],
    reloaded["smoothing"]
)

np.testing.assert_allclose(
    model.matrix,
    transition_model.matrix
)

print("[PASS] Fitted model reload verified")

pd.DataFrame(
    model.matrix,
    index=range(8),
    columns=range(8)
).to_csv(
    OUT / "transition_probability_matrix.csv"
)


print("===== VERIFYING REFERENCE INVARIANTS =====")

reference = DynamicSimplexReference(
    model, **parameters
)

invariant_checks = 0

for observed in range(8):

    for quarantined in range(8):

        if observed & ~quarantined:
            continue

        for healthy in range(8):

            streak = tuple(

                parameters["dwell_frames"]
                if healthy & (1 << j)
                else 0

                for j in range(3)
            )

            for forward in (False, True):

                state = (
                    observed,
                    quarantined,
                    streak,
                    forward
                )

                for action in reference.actions(state):

                    assert observed & ~action == 0

                    restored = quarantined & ~action

                    assert not restored & observed

                    assert restored & ~healthy == 0

                    if forward:
                        assert action == quarantined

                    invariant_checks += 1

print("[PASS] Exhaustive admissible-action invariants")


print("===== VERIFYING SWITCHING COST =====")

without_penalty = dict(parameters)

without_penalty["switching_weight"] = 0.0

first = DynamicSimplexReference(
    model, **parameters
)

second = DynamicSimplexReference(
    model, **without_penalty
)

state = (
    0,
    7,
    (5, 5, 5),
    False
)

reward_a, _ = first.transition(state, 0)
reward_b, _ = second.transition(state, 0)

assert np.isclose(
    reward_b - reward_a,
    parameters["switching_weight"]
)

print("[PASS] Reverse switching penalty verified")


print("===== MATCHED DEVELOPMENT VALIDATION =====")

rows = []

latencies = []

mcts_latencies = []

transition_losses = []

transition_brier = []

started = time.perf_counter()

for number, entry in enumerate(

    validation.to_dict("records"),

    start=1
):

    observed = load_observations(entry)

    label_path = verified_path(
        entry, "label_path"
    )

    with np.load(
        label_path, allow_pickle=False
    ) as file:

        active = file[
            "failure_active"
        ].astype(bool)

        onset = file[
            "failure_onset"
        ].astype(bool)

    assert observed.shape == active.shape
    assert onset.shape == active.shape

    masks = np.array([
        mask_from_flags(frame)
        for frame in observed
    ])

    probabilities = model.matrix[
        masks[:-1]
    ]

    realised = masks[1:]

    transition_losses.extend(
        -np.log(
            probabilities[
                np.arange(len(realised)),
                realised
            ]
        )
    )

    actual_next = observed[1:].astype(float)

    marginal = np.array([

        model.sensor_risk(mask)

        for mask in masks[:-1]
    ])

    transition_brier.extend(
        ((marginal - actual_next) ** 2).ravel()
    )


    policies = {

        "dynamic_simplex_reference":
            DynamicSimplexReference(
                model, **parameters
            ),

        "detection_only_dwell5":
            RecoverySupervisor(
                dwell_frames=5,
                risk_threshold=None
            )
    }


    for policy_name, policy in policies.items():

        modes = Counter()

        unsafe = 0

        withheld = 0

        observable_withheld = 0

        observed_faults_trusted = 0

        premature = 0

        evaluable = 0

        mode_switches = 0

        previous_mode = None

        episode_latencies = []

        searches = 0

        for t, current in enumerate(observed):

            clock = time.perf_counter()

            decision = policy.step(current)

            elapsed = (
                time.perf_counter() - clock
            ) * 1000

            episode_latencies.append(elapsed)

            if policy_name == "dynamic_simplex_reference":

                latencies.append(elapsed)

                if decision["search"]["simulations"]:

                    mcts_latencies.append(elapsed)
                    searches += 1

            quarantine = np.asarray(
                decision["quarantined"],
                dtype=bool
            )

            restored = np.asarray(
                decision["restored"],
                dtype=bool
            )

            observed_faults_trusted += int(
                (current & ~quarantine).sum()
            )

            assert not np.any(
                current & ~quarantine
            )

            # Oracle labels are used exclusively
            # for evaluation after the decision.

            unsafe += int(
                (active[t] & ~quarantine).sum()
            )

            withheld += int(
                (~active[t] & quarantine).sum()
            )

            observable_withheld += int(
                (~current & quarantine).sum()
            )

            if t + 20 < len(observed):

                evaluable += int(restored.sum())

                recurrence = onset[
                    t + 1:t + 21
                ].any(axis=0)

                premature += int(
                    (restored & recurrence).sum()
                )

            mode = decision["mode"]

            modes[mode] += 1

            if (
                previous_mode is not None
                and mode != previous_mode
            ):

                mode_switches += 1

            previous_mode = mode


        rows.append({

            "policy": policy_name,

            "dataset": entry["dataset"],

            "scenario": entry["scenario"],

            "episode_id": entry["episode_id"],

            "parent_episode_id":
                entry["parent_episode_id"],

            "frames": len(observed),

            "normal_frames": modes["normal"],

            "degraded_frames": modes["degraded"],

            "fallback_frames": modes["fallback"],

            "unsafe": unsafe,

            "withheld": withheld,

            "observable_withheld": observable_withheld,

            "observed_faults_trusted":
                observed_faults_trusted,

            "premature": premature,

            "evaluable": evaluable,

            "mode_switches": mode_switches,

            "mcts_searches": searches,

            "mean_latency_ms":
                float(np.mean(episode_latencies)),

            "p95_latency_ms":
                float(np.percentile(
                    episode_latencies, 95
                )),

            "max_latency_ms":
                float(max(episode_latencies))
        })


    # Preserve progress periodically.

    if number % 10 == 0 or number == len(validation):

        pd.DataFrame(rows).to_csv(
            OUT / "validation_replays_progress.csv",
            index=False
        )

        print(
            "Validation:",
            number,
            "/",
            len(validation),
            "| Seconds:",
            round(
                time.perf_counter() - started,
                1
            ),
            flush=True
        )


results = pd.DataFrame(rows)

assert len(results) == 448

assert (
    results.groupby("episode_id")["policy"]
    .nunique() == 2
).all()

assert results["observed_faults_trusted"].sum() == 0

results.to_csv(
    OUT / "matched_validation_replays.csv",
    index=False
)

columns = [

    "frames",

    "normal_frames",
    "degraded_frames",
    "fallback_frames",

    "unsafe",
    "withheld",
    "observable_withheld",
    "observed_faults_trusted",

    "premature",
    "evaluable",

    "mode_switches",
    "mcts_searches"
]

comparison = results.groupby(
    "policy"
)[columns].sum()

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

comparison.to_csv(
    OUT / "reference_policy_comparison.csv"
)

domain = results.groupby(
    ["policy", "dataset", "scenario"]
)[columns].sum()

domain["fallback_rate"] = (
    domain["fallback_frames"] /
    domain["frames"]
)

domain.to_csv(
    OUT / "reference_domain_comparison.csv"
)


def latency_summary(values):

    if not values:
        return None

    return {

        "measurements": len(values),

        "mean_ms": float(np.mean(values)),

        "p95_ms": float(
            np.percentile(values, 95)
        ),

        "p99_ms": float(
            np.percentile(values, 99)
        ),

        "max_ms": float(max(values))
    }


runtime = {

    "all_reference_decisions":
        latency_summary(latencies),

    "mcts_decisions":
        latency_summary(mcts_latencies),

    "scope":
        "Offline policy execution only; excludes worker transport and CARLA"
}

(OUT / "runtime_summary.json").write_text(
    json.dumps(runtime, indent=2)
)

prediction_diagnostics = {

    "one_step_joint_state_log_loss":
        float(np.mean(transition_losses)),

    "one_step_marginal_sensor_brier":
        float(np.mean(transition_brier)),

    "prediction_scope":
        "Observable next-frame state; not V5 recurrence AP"
}

(OUT / "transition_validation_metrics.json").write_text(
    json.dumps(prediction_diagnostics, indent=2)
)


print("===== REFERENCE DEVELOPMENT RESULTS =====")

print(comparison.to_string())

print("===== RUNTIME SUMMARY =====")

print(json.dumps(runtime, indent=2))


print("===== VERIFYING INPUT INTEGRITY =====")

for name, expected in input_hashes.items():

    assert sha(ROOT / name) == expected, name

for name, expected in source_hashes.items():

    assert sha(ROOT / name) == expected, name

(OUT / "source_hashes.json").write_text(
    json.dumps(
        input_hashes | source_hashes,
        indent=2
    )
)

ref = comparison.loc[
    "dynamic_simplex_reference"
]

runtime_gate = bool(
    max(latencies) < 2000
)

assert len(latencies) == int(ref["frames"])

frozen = {

    "policy_id": "dynamic_simplex_reference",

    "configuration": parameters,

    "transition_model_path":
        str(model_path.relative_to(ROOT)),

    "transition_model_sha256":
        sha(model_path),

    "implementation_sha256":
        sha(
            ROOT /
            "Scripts/v5_extension/dynamic_simplex_reference.py"
        ),

    "parameters_changed_after_validation": False,

    "reference_scope":
        "Dynamic Simplex-inspired reference reimplementation",

    "offline_runtime_gate_passed": runtime_gate,

    "independent_live_experiment_approved": False
}

(
    ROOT /
    "Configs/v5_extension/frozen_reference_policy.json"
).write_text(
    json.dumps(frozen, indent=2)
)


report = {

    "completed_implementation_step": 106,

    "training_parents": len(train_parents),

    "validation_parents": len(validation_parents),

    "training_episodes": len(train),

    "validation_episodes": len(validation),

    "fitted_transitions": expected_transitions,

    "compared_policies": 2,

    "matched_validation_replays": len(results),

    "reference_validation_frames": int(ref["frames"]),

    "admissible_action_invariant_checks":
        invariant_checks,

    "observable_faults_trusted":
        int(ref["observed_faults_trusted"]),

    "unsafe_sensor_frames": int(ref["unsafe"]),

    "healthy_sensor_frames_withheld":
        int(ref["withheld"]),

    "reference_normal_rate":
        float(ref["normal_rate"]),

    "reference_fallback_rate":
        float(ref["fallback_rate"]),

    "mcts_searches_executed":
        int(ref["mcts_searches"]),

    "reference_mean_latency_ms":
        float(np.mean(latencies)),

    "reference_p95_latency_ms":
        float(np.percentile(latencies, 95)),

    "reference_max_latency_ms":
        float(max(latencies)),

    "offline_runtime_gate_passed":
        runtime_gate,

    "development_transition_model_fitted": True,

    "development_validation_completed": True,

    "reference_parameters_retained": True,

    "reference_policy_tuned_on_validation": False,

    "live_worker_integration_completed": False,

    "independent_test_observations_loaded": False,

    "validation_used_for_transition_fitting": False,

    "ground_truth_used_for_online_decisions": False,

    "exact_original_dynamic_simplex_reproduced": False,

    "new_carla_simulations_executed": 0,

    "real_world_safety_certified": False,

    "previous_artifacts_unchanged": True,

    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

print("[PASS] Reference development validation completed")

