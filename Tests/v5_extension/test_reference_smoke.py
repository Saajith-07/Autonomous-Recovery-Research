import sys
import json
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path.cwd()

sys.path.insert(
    0, str(ROOT / "Scripts")
)

sys.path.insert(
    0, str(ROOT / "Scripts/v5_extension")
)

from recurrence_memory import observable_faults

from dynamic_simplex_reference import (
    ObservableTransitionModel,
    DynamicSimplexReference
)


OUT = ROOT / "Results/v5_extension/reference_implementation"

OUT.mkdir(parents=True, exist_ok=True)

configuration = json.loads(
    (ROOT / "Configs/v5_extension/reference_policy.json")
    .read_text()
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

print("===== TESTING STOCHASTIC TRANSITIONS =====")

synthetic = np.zeros((5000, 3), dtype=bool)

synthetic[100:110, 0] = True
synthetic[200:220, 1] = True
synthetic[300:310, 2] = True
synthetic[400:420, :2] = True

model = ObservableTransitionModel.fit(
    [synthetic],
    smoothing=0.5
)

assert model.counts.sum() == 4999
assert np.allclose(model.matrix.sum(axis=1), 1)
assert np.isfinite(model.matrix).all()

print("[PASS] Joint transition probabilities normalized")

print("===== TESTING EPISODE BOUNDARIES =====")

boundary = ObservableTransitionModel.fit([
    np.zeros((3, 3), dtype=bool),
    np.ones((3, 3), dtype=bool)
])

assert boundary.counts.sum() == 4
assert boundary.counts[0, 7] == 0

print("[PASS] No transitions across episode boundaries")

print("===== TESTING SHARED OBSERVATION INTERFACE =====")

observation = np.zeros((1, 3, 5), dtype=np.float32)

observation[:, :, 0] = 1
observation[:, :, 3] = 1

assert not observable_faults(observation).any()

# Simulate missing camera and invalid LiDAR.
observation[0, 0, 0] = 0
observation[0, 1, 3] = 0

faults = observable_faults(observation)[0]

assert faults.tolist() == [True, True, False]

reference = DynamicSimplexReference(
    model, **parameters
)

result = reference.step(faults)

assert result["quarantined"][:2].all()
assert result["mode"] == "fallback"

print("[PASS] Missing and invalid sensors quarantined")

print("===== TESTING REVERSE SWITCHING AND MCTS =====")

# Controlled synthetic transition distribution.
# This is not a development-fitted model.

counts = np.zeros((8, 8))

for state in range(8):

    counts[state, 0] = 10000

low_risk_model = ObservableTransitionModel(counts)

episodes = []

for run in range(2):

    policy = DynamicSimplexReference(
        low_risk_model,
        **parameters
    )

    sequence = []

    scheduled = (
        [[False, False, False]] * 10
        + [[True, True, False]] * 10
        + [[False, False, False]] * 40
    )

    search_evidence = []

    for step, current in enumerate(scheduled):

        current = np.asarray(current, dtype=bool)

        answer = policy.step(current)

        assert not np.any(
            current & ~answer["quarantined"]
        )

        if 20 <= step < 24:

            assert answer["quarantined"][:2].all()

        search = answer["search"]

        if search["simulations"] > 0:

            assert search["simulations"] == 500
            assert search["expanded_nodes"] > 0
            assert search["rollout_steps"] > 0
            assert search["backups"] >= 500
            assert sum(
                search["root_visits"].values()
            ) == 500

            search_evidence.append(search)

        sequence.append({
            "step": step,
            "observed_faults": current.tolist(),
            "quarantined": answer["quarantined"].tolist(),
            "restored": answer["restored"].tolist(),
            "mode": answer["mode"]
        })

    assert policy.mcts_decisions > 0

    assert search_evidence

    assert sequence[-1]["mode"] == "normal"

    episodes.append(sequence)

assert episodes[0] == episodes[1]

print("[PASS] Recovery dwell requirement enforced")
print("[PASS] MCTS tree expansion verified")
print("[PASS] Multi-step rollouts verified")
print("[PASS] Tree value backup verified")
print("[PASS] Synthetic reverse switching verified")
print("[PASS] Deterministic seed reproducibility verified")

(OUT / "synthetic_reference_trace.json").write_text(
    json.dumps(episodes[0], indent=2)
)

(OUT / "synthetic_mcts_search.json").write_text(
    json.dumps(search_evidence, indent=2)
)

(OUT / "synthetic_transition_model.json").write_text(
    json.dumps(model.to_dict(), indent=2)
)

files = [

    "Scripts/v5_extension/dynamic_simplex_reference.py",

    "Configs/v5_extension/reference_policy.json",

    "Tests/v5_extension/test_reference_smoke.py"
]

hashes = {

    name: hashlib.sha256(
        (ROOT / name).read_bytes()
    ).hexdigest()

    for name in files
}

(OUT / "source_hashes.json").write_text(
    json.dumps(hashes, indent=2)
)

report = {

    "completed_implementation_step": 105,

    "reference_policy": "dynamic_simplex_reference",

    "reference_type":
        "Dynamic Simplex-inspired reference reimplementation",

    "reference_implementation_completed": True,

    "joint_sensor_fault_states": 8,

    "myopic_forward_switching_implemented": True,

    "mcts_reverse_switching_implemented": True,

    "uct_tree_selection_implemented": True,

    "mcts_simulations_per_search": 500,

    "planning_horizon_frames": 12,

    "stochastic_transition_model_implemented": True,

    "tree_expansion_verified": True,

    "multi_step_rollouts_verified": True,

    "tree_value_backup_verified": True,

    "observable_fault_quarantine_verified": True,

    "episode_boundary_isolation_verified": True,

    "shared_observation_interface_verified": True,

    "synthetic_reverse_switching_verified": True,

    "deterministic_reproducibility_verified": True,

    "development_transition_model_fitted": False,

    "development_validation_completed": False,

    "live_worker_integration_completed": False,

    "reference_parameters_finalized": False,

    "exact_original_dynamic_simplex_reproduced": False,

    "independent_test_observations_loaded": False,

    "new_carla_simulations_executed": 0,

    "previous_project_files_modified": False,

    "real_world_safety_certified": False,

    "all_implementation_checks_passed": True
}

(OUT / "verification.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

print("=" * 65)
print("REFERENCE IMPLEMENTATION SMOKE TEST PASSED")
print("=" * 65)
